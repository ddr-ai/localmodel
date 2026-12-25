import Foundation

struct InstalledModel: Identifiable, Codable, Hashable, Sendable {
    let id: String
    let repoId: String
    let fileName: String
    let relativePath: String
    let sizeBytes: Int64
    let quantization: String
    let downloadedAt: Date

    var displayTitle: String {
        let base = (fileName as NSString).deletingPathExtension
        return base
    }

    var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: sizeBytes, countStyle: .file)
    }

    var localURL: URL {
        ModelDownloadManager.modelsDirectoryURL.appendingPathComponent(relativePath)
    }
}

struct ActiveDownloadState: Identifiable, Sendable {
    let id: String
    let file: HFModelFile
    var bytesWritten: Int64
    var totalBytesExpected: Int64
    var speedBytesPerSec: Double
    var isPaused: Bool
    var errorMessage: String?

    var fractionCompleted: Double {
        let denom = max(totalBytesExpected, file.sizeBytes)
        guard denom > 0 else { return 0 }
        return min(1.0, max(0.0, Double(bytesWritten) / Double(denom)))
    }

    var formattedProgress: String {
        let written = ByteCountFormatter.string(fromByteCount: bytesWritten, countStyle: .file)
        let denom = max(totalBytesExpected, file.sizeBytes)
        if denom > 0 {
            let total = ByteCountFormatter.string(fromByteCount: denom, countStyle: .file)
            return "\(written) / \(total)"
        }
        return written
    }

    var formattedSpeedAndETA: String {
        if isPaused { return "Paused • Ready to resume" }
        if let err = errorMessage { return err }
        guard speedBytesPerSec > 1024 else { return "Connecting to Hugging Face CDN…" }
        let speedStr = ByteCountFormatter.string(fromByteCount: Int64(speedBytesPerSec), countStyle: .file) + "/s"
        let denom = max(totalBytesExpected, file.sizeBytes)
        let remaining = denom - bytesWritten
        if remaining > 0 {
            let seconds = Int(Double(remaining) / speedBytesPerSec)
            let mins = seconds / 60
            let secs = seconds % 60
            if mins > 0 {
                return "\(speedStr) • \(mins)m \(secs)s left"
            }
            return "\(speedStr) • \(secs)s left"
        }
        return speedStr
    }
}

/// Resumable GGUF & Hugging Face artifact download manager with disk persistence, resume data, and Files app import.
@MainActor
final class ModelDownloadManager: NSObject, ObservableObject {
    static let shared = ModelDownloadManager()

    @Published private(set) var installedModels: [InstalledModel] = []
    @Published private(set) var activeDownloads: [String: ActiveDownloadState] = [:]
    @Published var lastErrorMessage: String?

    private var session: URLSession!
    private var downloadTasks: [String: URLSessionDownloadTask] = [:]
    private var taskKeyByIdentifier: [Int: String] = [:]
    private var resumeDataByKey: [String: Data] = [:]
    private var speedTrackers: [String: (timestamp: TimeInterval, bytes: Int64)] = [:]

    nonisolated static var modelsDirectoryURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let dir = docs.appendingPathComponent("Models", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    nonisolated private static var registryFileURL: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        return support.appendingPathComponent("InstalledModels.json")
    }

    nonisolated private static var resumeCacheDirectoryURL: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first!
        let dir = caches.appendingPathComponent("ModelResumeData", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private override init() {
        super.init()
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 60 * 60 * 6
        config.waitsForConnectivity = true
        self.session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        loadRegistryAndReconcileDisk()
    }

    func isInstalled(_ file: HFModelFile) -> Bool {
        installedModels.contains { $0.id == file.id || $0.fileName == sanitizedRelativeFileName(for: file) }
    }

    func installedModel(for id: String?) -> InstalledModel? {
        guard let id else { return installedModels.first }
        return installedModels.first(where: { $0.id == id }) ?? installedModels.first
    }

    func startDownload(file: HFModelFile) {
        let key = file.id
        if let existing = activeDownloads[key], !existing.isPaused && existing.errorMessage == nil {
            return
        }

        // Check free disk space with 512 MB safety buffer
        if file.sizeBytes > 0, let freeBytes = Self.availableDiskBytes(), freeBytes < file.sizeBytes + 512 * 1024 * 1024 {
            let needed = ByteCountFormatter.string(fromByteCount: file.sizeBytes, countStyle: .file)
            let free = ByteCountFormatter.string(fromByteCount: freeBytes, countStyle: .file)
            lastErrorMessage = "Not enough free storage on iPhone (\(free) available, \(needed) required)."
            return
        }

        let task: URLSessionDownloadTask
        if let savedResume = resumeDataByKey[key] ?? loadPersistedResumeData(forKey: key) {
            resumeDataByKey.removeValue(forKey: key)
            removePersistedResumeData(forKey: key)
            task = session.downloadTask(withResumeData: savedResume)
        } else {
            var request = URLRequest(url: file.downloadURL)
            request.setValue("LocalModel-iOS/1.0", forHTTPHeaderField: "User-Agent")
            if let token = KeychainHelper.readHuggingFaceToken() {
                request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            task = session.downloadTask(with: request)
        }

        let previousBytes = activeDownloads[key]?.bytesWritten ?? 0
        activeDownloads[key] = ActiveDownloadState(
            id: key,
            file: file,
            bytesWritten: previousBytes,
            totalBytesExpected: file.sizeBytes,
            speedBytesPerSec: 0,
            isPaused: false,
            errorMessage: nil
        )

        downloadTasks[key] = task
        taskKeyByIdentifier[task.taskIdentifier] = key
        speedTrackers[key] = (Date().timeIntervalSinceReferenceDate, previousBytes)
        task.resume()
    }

    func pauseDownload(key: String) {
        guard let task = downloadTasks.removeValue(forKey: key) else { return }
        taskKeyByIdentifier.removeValue(forKey: task.taskIdentifier)
        task.cancel { [weak self] data in
            Task { @MainActor in
                guard let self else { return }
                if let data {
                    self.resumeDataByKey[key] = data
                    self.persistResumeData(data, forKey: key)
                }
                if var state = self.activeDownloads[key] {
                    state.isPaused = true
                    state.speedBytesPerSec = 0
                    self.activeDownloads[key] = state
                }
            }
        }
    }

    func cancelDownload(key: String) {
        if let task = downloadTasks.removeValue(forKey: key) {
            taskKeyByIdentifier.removeValue(forKey: task.taskIdentifier)
            task.cancel()
        }
        resumeDataByKey.removeValue(forKey: key)
        removePersistedResumeData(forKey: key)
        speedTrackers.removeValue(forKey: key)
        activeDownloads.removeValue(forKey: key)
    }

    func deleteInstalledModel(_ model: InstalledModel) {
        try? FileManager.default.removeItem(at: model.localURL)
        installedModels.removeAll { $0.id == model.id }
        saveRegistry()
    }

    /// Import a `.gguf` file directly from the iOS Files app / AirDrop / iCloud Drive.
    func importLocalGGUF(from externalURL: URL) throws -> InstalledModel {
        let accessed = externalURL.startAccessingSecurityScopedResource()
        defer {
            if accessed { externalURL.stopAccessingSecurityScopedResource() }
        }

        let fileName = externalURL.lastPathComponent
        guard fileName.lowercased().hasSuffix(".gguf") else {
            throw NSError(
                domain: "LocalModel",
                code: 400,
                userInfo: [NSLocalizedDescriptionKey: "Only .gguf model files can be loaded directly by the Metal inference engine."]
            )
        }

        let destURL = Self.modelsDirectoryURL.appendingPathComponent(fileName)
        if destURL.standardizedFileURL != externalURL.standardizedFileURL {
            if FileManager.default.fileExists(atPath: destURL.path) {
                try FileManager.default.removeItem(at: destURL)
            }
            try FileManager.default.copyItem(at: externalURL, to: destURL)
        }

        let attrs = try FileManager.default.attributesOfItem(atPath: destURL.path)
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        let pseudoFile = HFModelFile(repoId: "local/imported", rfilename: fileName, sizeBytes: size)

        let installed = InstalledModel(
            id: "local/\(fileName)",
            repoId: "Local Import",
            fileName: fileName,
            relativePath: fileName,
            sizeBytes: size,
            quantization: pseudoFile.quantizationBadge,
            downloadedAt: Date()
        )
        installedModels.removeAll { $0.relativePath == fileName }
        installedModels.insert(installed, at: 0)
        saveRegistry()
        return installed
    }

    /// Re-scan `Documents/Models` so any `.gguf` dropped via Finder/iTunes File Sharing appears automatically.
    func refreshDiskModels() {
        loadRegistryAndReconcileDisk()
    }

    private func sanitizedRelativeFileName(for file: HFModelFile) -> String {
        let ownerPrefix = file.repoId.replacingOccurrences(of: "/", with: "__")
        return "\(ownerPrefix)__\(file.fileName)"
    }

    private func loadRegistryAndReconcileDisk() {
        var loaded: [InstalledModel] = []
        if let data = try? Data(contentsOf: Self.registryFileURL),
           let decoded = try? JSONDecoder().decode([InstalledModel].self, from: data) {
            loaded = decoded.filter { FileManager.default.fileExists(atPath: $0.localURL.path) }
        }

        // Also discover any .gguf files placed directly in Documents/Models via iOS File Sharing
        if let urls = try? FileManager.default.contentsOfDirectory(
            at: Self.modelsDirectoryURL,
            includingPropertiesForKeys: [.fileSizeKey, .creationDateKey],
            options: [.skipsHiddenFiles]
        ) {
            for url in urls where url.pathExtension.lowercased() == "gguf" {
                let rel = url.lastPathComponent
                if !loaded.contains(where: { $0.relativePath == rel }) {
                    let vals = try? url.resourceValues(forKeys: [.fileSizeKey, .creationDateKey])
                    let size = Int64(vals?.fileSize ?? 0)
                    let pseudo = HFModelFile(repoId: "local/shared", rfilename: rel, sizeBytes: size)
                    loaded.append(
                        InstalledModel(
                            id: "local/\(rel)",
                            repoId: "On-Device File Sharing",
                            fileName: rel,
                            relativePath: rel,
                            sizeBytes: size,
                            quantization: pseudo.quantizationBadge,
                            downloadedAt: vals?.creationDate ?? Date()
                        )
                    )
                }
            }
        }

        installedModels = loaded.sorted { $0.downloadedAt > $1.downloadedAt }
        saveRegistry()
    }

    private func saveRegistry() {
        if let data = try? JSONEncoder().encode(installedModels) {
            try? data.write(to: Self.registryFileURL, options: .atomic)
        }
    }

    private func resumeFileURL(forKey key: String) -> URL {
        let safe = key.replacingOccurrences(of: "/", with: "__")
        return Self.resumeCacheDirectoryURL.appendingPathComponent("\(safe).resume")
    }

    private func persistResumeData(_ data: Data, forKey key: String) {
        try? data.write(to: resumeFileURL(forKey: key), options: .atomic)
    }

    private func loadPersistedResumeData(forKey key: String) -> Data? {
        try? Data(contentsOf: resumeFileURL(forKey: key))
    }

    private func removePersistedResumeData(forKey key: String) {
        try? FileManager.default.removeItem(at: resumeFileURL(forKey: key))
    }

    private static func availableDiskBytes() -> Int64? {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        if let values = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let avail = values.volumeAvailableCapacityForImportantUsage {
            return avail
        }
        return nil
    }
}

extension ModelDownloadManager: URLSessionDownloadDelegate {
    nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let taskId = downloadTask.taskIdentifier
        let now = Date().timeIntervalSinceReferenceDate

        Task { @MainActor in
            guard let key = self.taskKeyByIdentifier[taskId],
                  var state = self.activeDownloads[key] else { return }

            state.bytesWritten = totalBytesWritten
            if totalBytesExpectedToWrite > 0 {
                state.totalBytesExpected = totalBytesExpectedToWrite
            }

            if let prev = self.speedTrackers[key] {
                let dt = now - prev.timestamp
                if dt >= 0.45 {
                    let instant = Double(totalBytesWritten - prev.bytes) / dt
                    state.speedBytesPerSec = state.speedBytesPerSec > 0
                        ? (state.speedBytesPerSec * 0.6 + instant * 0.4)
                        : instant
                    self.speedTrackers[key] = (now, totalBytesWritten)
                }
            } else {
                self.speedTrackers[key] = (now, totalBytesWritten)
            }

            self.activeDownloads[key] = state
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let taskId = downloadTask.taskIdentifier

        // Check HTTP status before moving temporary file; URLSessionDownloadTask deletes `location` right after this method returns!
        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            let status = http.statusCode
            Task { @MainActor in
                guard let key = self.taskKeyByIdentifier.removeValue(forKey: taskId),
                      var state = self.activeDownloads[key] else { return }
                self.downloadTasks.removeValue(forKey: key)
                state.isPaused = true
                if status == 401 || status == 403 {
                    state.errorMessage = "HTTP \(status): Gated repo — add Hugging Face token in Settings."
                } else {
                    state.errorMessage = "HTTP \(status) from Hugging Face."
                }
                self.activeDownloads[key] = state
                self.lastErrorMessage = state.errorMessage
            }
            return
        }

        // Copy/move out of ephemeral CFNetwork temp path immediately on delegate thread
        let stagingName = "completed_\(UUID().uuidString).tmp"
        let stagingURL = Self.modelsDirectoryURL.appendingPathComponent(stagingName)
        do {
            if FileManager.default.fileExists(atPath: stagingURL.path) {
                try FileManager.default.removeItem(at: stagingURL)
            }
            try FileManager.default.moveItem(at: location, to: stagingURL)
        } catch {
            let msg = error.localizedDescription
            Task { @MainActor in
                if let key = self.taskKeyByIdentifier.removeValue(forKey: taskId) {
                    self.downloadTasks.removeValue(forKey: key)
                    self.activeDownloads.removeValue(forKey: key)
                }
                self.lastErrorMessage = "Failed saving downloaded model: \(msg)"
            }
            return
        }

        Task { @MainActor in
            guard let key = self.taskKeyByIdentifier.removeValue(forKey: taskId),
                  let state = self.activeDownloads.removeValue(forKey: key) else {
                try? FileManager.default.removeItem(at: stagingURL)
                return
            }
            self.downloadTasks.removeValue(forKey: key)
            self.speedTrackers.removeValue(forKey: key)
            self.removePersistedResumeData(forKey: key)

            let relative = self.sanitizedRelativeFileName(for: state.file)
            let finalURL = Self.modelsDirectoryURL.appendingPathComponent(relative)
            do {
                if FileManager.default.fileExists(atPath: finalURL.path) {
                    try FileManager.default.removeItem(at: finalURL)
                }
                try FileManager.default.moveItem(at: stagingURL, to: finalURL)
                let attrs = try FileManager.default.attributesOfItem(atPath: finalURL.path)
                let actualSize = (attrs[.size] as? NSNumber)?.int64Value ?? state.file.sizeBytes

                let installed = InstalledModel(
                    id: state.file.id,
                    repoId: state.file.repoId,
                    fileName: state.file.fileName,
                    relativePath: relative,
                    sizeBytes: actualSize,
                    quantization: state.file.quantizationBadge,
                    downloadedAt: Date()
                )
                self.installedModels.removeAll { $0.id == installed.id || $0.relativePath == relative }
                self.installedModels.insert(installed, at: 0)
                self.saveRegistry()
            } catch {
                try? FileManager.default.removeItem(at: stagingURL)
                self.lastErrorMessage = "Could not finalize model file: \(error.localizedDescription)"
            }
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        guard let error else { return }
        let nsError = error as NSError
        // Ignore intentional cancel/pause
        if nsError.domain == NSURLErrorDomain && nsError.code == NSURLErrorCancelled {
            return
        }
        let taskId = task.taskIdentifier
        let resumeData = nsError.userInfo[NSURLSessionDownloadTaskResumeData] as? Data
        let desc = nsError.localizedDescription

        Task { @MainActor in
            guard let key = self.taskKeyByIdentifier.removeValue(forKey: taskId),
                  var state = self.activeDownloads[key] else { return }
            self.downloadTasks.removeValue(forKey: key)
            if let resumeData {
                self.resumeDataByKey[key] = resumeData
                self.persistResumeData(resumeData, forKey: key)
            }
            state.isPaused = true
            state.speedBytesPerSec = 0
            state.errorMessage = "Interrupted (\(desc)). Tap Resume to continue."
            self.activeDownloads[key] = state
        }
    }
}
