import SwiftUI

struct HuggingFaceExplorerScreen: View {
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    @EnvironmentObject private var chatVM: ChatViewModel

    let onModelLoaded: () -> Void

    @State private var searchText: String = ""
    @State private var selectedCategory: HFCategoryFilter = .featured
    @State private var sortOrder: HFSortOrder = .downloads
    @State private var ggufOnly: Bool = true
    @State private var repositories: [HFRepositorySummary] = HuggingFaceClient.featuredRepositories
    @State private var isSearching: Bool = false
    @State private var searchError: String?
    @State private var selectedRepo: HFRepositorySummary?

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                controlsHeader

                if !downloadManager.activeDownloads.isEmpty {
                    activeDownloadsStrip
                }

                if let err = searchError ?? downloadManager.lastErrorMessage {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.yellow)
                        Text(err)
                            .font(.caption)
                        Spacer()
                        Button("Dismiss") {
                            searchError = nil
                            downloadManager.lastErrorMessage = nil
                        }
                        .font(.caption.weight(.semibold))
                    }
                    .padding(10)
                    .background(Color.orange.opacity(0.20))
                }

                if isSearching {
                    Spacer()
                    ProgressView("Searching Hugging Face Hub…")
                    Spacer()
                } else {
                    List(repositories) { repo in
                        Button {
                            selectedRepo = repo
                        } label: {
                            HFRepoRowView(repo: repo)
                        }
                        .listRowBackground(Color.white.opacity(0.05))
                    }
                    .listStyle(.plain)
                    .refreshable {
                        await runSearch()
                    }
                }
            }
            .background(Color(red: 0.04, green: 0.06, blue: 0.10).ignoresSafeArea())
            .navigationTitle("Hugging Face Hub")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(
                text: $searchText,
                placement: .navigationBarDrawer(displayMode: .always),
                prompt: "Search any HF model or paste owner/repo…"
            )
            .onSubmit(of: .search) {
                Task { await runSearch() }
            }
            .onChange(of: selectedCategory) { _, _ in
                Task { await runSearch() }
            }
            .onChange(of: sortOrder) { _, _ in
                Task { await runSearch() }
            }
            .onChange(of: ggufOnly) { _, _ in
                Task { await runSearch() }
            }
            .sheet(item: $selectedRepo) { repo in
                HFRepositoryFilesSheet(
                    repo: repo,
                    onSearchGGUFVariant: { baseName in
                        selectedRepo = nil
                        ggufOnly = true
                        selectedCategory = .anyHub
                        searchText = "\(baseName) GGUF"
                        Task { await runSearch() }
                    },
                    onLoadedModel: {
                        selectedRepo = nil
                        onModelLoaded()
                    }
                )
            }
        }
    }

    private var controlsHeader: some View {
        VStack(spacing: 8) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(HFCategoryFilter.allCases) { category in
                        Button {
                            selectedCategory = category
                        } label: {
                            Text(category.rawValue)
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 7)
                                .background(selectedCategory == category ? Color.blue : Color.white.opacity(0.08))
                                .foregroundStyle(.white)
                                .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 14)
            }

            HStack {
                Toggle(isOn: $ggufOnly) {
                    Text("On-Device GGUF Filter")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .toggleStyle(.switch)
                .tint(.blue)

                Spacer()

                Menu {
                    ForEach(HFSortOrder.allCases) { order in
                        Button {
                            sortOrder = order
                        } label: {
                            Label(order.label, systemImage: sortOrder == order ? "checkmark" : "arrow.up.arrow.down")
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "arrow.up.arrow.down")
                        Text(sortOrder.label)
                    }
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.white.opacity(0.08))
                    .clipShape(Capsule())
                }
            }
            .padding(.horizontal, 14)
        }
        .padding(.vertical, 8)
        .background(Color(red: 0.07, green: 0.09, blue: 0.14))
    }

    private var activeDownloadsStrip: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("ACTIVE DOWNLOADS")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.cyan)

            ForEach(Array(downloadManager.activeDownloads.values).sorted(by: { $0.id < $1.id })) { dl in
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text(dl.file.fileName)
                            .font(.caption.weight(.semibold))
                            .lineLimit(1)
                        Spacer()
                        Text(dl.formattedProgress)
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    ProgressView(value: dl.fractionCompleted)
                        .tint(.cyan)
                    HStack {
                        Text(dl.formattedSpeedAndETA)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Spacer()
                        if dl.isPaused {
                            Button("Resume") {
                                downloadManager.startDownload(file: dl.file)
                            }
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.cyan)
                        } else {
                            Button("Pause") {
                                downloadManager.pauseDownload(key: dl.id)
                            }
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.orange)
                        }
                        Button("Cancel") {
                            downloadManager.cancelDownload(key: dl.id)
                        }
                        .font(.caption)
                        .foregroundStyle(.red)
                    }
                }
                .padding(10)
                .background(Color.white.opacity(0.06))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color(red: 0.06, green: 0.10, blue: 0.16))
    }

    private func runSearch() async {
        isSearching = true
        searchError = nil
        do {
            let results = try await HuggingFaceClient.shared.searchModels(
                query: searchText,
                category: selectedCategory,
                sort: sortOrder,
                ggufOnly: ggufOnly
            )
            repositories = results
        } catch {
            searchError = error.localizedDescription
        }
        isSearching = false
    }
}

private struct HFRepoRowView: View {
    let repo: HFRepositorySummary

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(repo.displayName)
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.white)
                Spacer()
                if repo.isGated {
                    Label("Gated", systemImage: "lock.fill")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.orange.opacity(0.22))
                        .foregroundStyle(.orange)
                        .clipShape(Capsule())
                }
                if repo.hasGGUFTag {
                    Text("GGUF")
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.green.opacity(0.22))
                        .foregroundStyle(.green)
                        .clipShape(Capsule())
                }
            }

            Text(repo.id)
                .font(.caption)
                .foregroundStyle(.secondary)

            HStack(spacing: 12) {
                if let downloads = repo.downloads {
                    Label(downloads.formatted(.number.notation(.compactName)), systemImage: "arrow.down.circle")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                if let likes = repo.likes {
                    Label(likes.formatted(.number.notation(.compactName)), systemImage: "heart.fill")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                if repo.isCodingFocused {
                    Label("Code Optimized", systemImage: "chevron.left.forwardslash.chevron.right")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.cyan)
                }
            }
        }
        .padding(.vertical, 4)
    }
}

private struct HFRepositoryFilesSheet: View {
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    let repo: HFRepositorySummary
    let onSearchGGUFVariant: (String) -> Void
    let onLoadedModel: () -> Void

    @State private var files: [HFModelFile] = []
    @State private var isLoading = true
    @State private var errorMessage: String?
    @State private var showNonGGUFFiles = false

    private let hardware = DeviceHardwareProfile.current

    private var runnableGGUFFiles: [HFModelFile] {
        files.filter { $0.isGGUF && !$0.isVocabularyOrMMProj }
    }

    var body: some View {
        NavigationStack {
            Group {
                if isLoading {
                    ProgressView("Inspecting repository files on Hugging Face…")
                } else if let errorMessage {
                    VStack(spacing: 14) {
                        Image(systemName: "lock.trianglebadge.exclamationmark.fill")
                            .font(.largeTitle)
                            .foregroundStyle(.orange)
                        Text(errorMessage)
                            .font(.subheadline)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 24)
                    }
                } else {
                    List {
                        Section {
                            VStack(alignment: .leading, spacing: 6) {
                                Text(repo.id)
                                    .font(.headline)
                                Text("Device profile: \(hardware.marketingName) (\(String(format: "%.1f", hardware.totalRAMGiB)) GB unified RAM). Q4_K_M and Q5_K_M quantizations give the best accuracy, coding quality, and Metal speed.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }

                        if runnableGGUFFiles.isEmpty {
                            Section("Repository Format Notice") {
                                VStack(alignment: .leading, spacing: 10) {
                                    Text("This repository contains raw PyTorch/Safetensors weights rather than pre-quantized .gguf weights.")
                                        .font(.footnote)
                                        .foregroundStyle(.orange)

                                    Button {
                                        let base = repo.displayName.replacingOccurrences(of: "-Instruct", with: "")
                                        onSearchGGUFVariant(base)
                                    } label: {
                                        Label("Find GGUF Quantized Version on Hugging Face", systemImage: "magnifyingglass.circle.fill")
                                            .font(.subheadline.weight(.semibold))
                                    }

                                    Toggle("Show All Raw Repository Files (\(files.count))", isOn: $showNonGGUFFiles)
                                        .font(.caption)
                                }
                            }
                        } else {
                            Section("Runnable GGUF Quantizations (\(runnableGGUFFiles.count))") {
                                ForEach(runnableGGUFFiles) { file in
                                    HFFileDownloadCard(
                                        file: file,
                                        fitTier: hardware.evaluateModelFit(fileSizeBytes: file.sizeBytes),
                                        onLoadInstalled: { installed in
                                            Task {
                                                await chatVM.loadSelectedModel(installed)
                                                onLoadedModel()
                                            }
                                        }
                                    )
                                }
                            }
                        }

                        if showNonGGUFFiles {
                            Section("All Repository Artifacts") {
                                ForEach(files.filter { !$0.isGGUF }) { file in
                                    HFFileDownloadCard(
                                        file: file,
                                        fitTier: hardware.evaluateModelFit(fileSizeBytes: file.sizeBytes),
                                        onLoadInstalled: { _ in }
                                    )
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle(repo.displayName)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Close") { dismiss() }
                }
            }
            .task {
                await fetchFiles()
            }
        }
    }

    private func fetchFiles() async {
        isLoading = true
        errorMessage = nil
        do {
            files = try await HuggingFaceClient.shared.listRepositoryFiles(repoId: repo.id)
        } catch {
            errorMessage = error.localizedDescription
        }
        isLoading = false
    }
}

private struct HFFileDownloadCard: View {
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    let file: HFModelFile
    let fitTier: DeviceHardwareProfile.ModelFitTier
    let onLoadInstalled: (InstalledModel) -> Void

    private var fitColor: Color {
        switch fitTier {
        case .optimal: return .green
        case .highCapacity: return .cyan
        case .tightFit: return .orange
        case .exceedsRAM: return .red
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(file.quantizationBadge)
                    .font(.caption.weight(.bold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.blue.opacity(0.24))
                    .foregroundStyle(.cyan)
                    .clipShape(Capsule())

                Text(file.formattedSize)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.white)

                Spacer()

                Text(fitTier.shortBadge)
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(fitColor.opacity(0.18))
                    .foregroundStyle(fitColor)
                    .clipShape(Capsule())
            }

            Text(file.fileName)
                .font(.footnote.weight(.medium))
                .foregroundStyle(.white.opacity(0.92))

            Text(file.qualityNote)
                .font(.caption2)
                .foregroundStyle(.secondary)

            if file.isSplitShard {
                Text("Note: Multi-shard split GGUF file — prefer single-file quantizations when available.")
                    .font(.caption2)
                    .foregroundStyle(.orange)
            }

            if let active = downloadManager.activeDownloads[file.id] {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: active.fractionCompleted)
                        .tint(.cyan)
                    HStack {
                        Text("\(active.formattedProgress) • \(active.formattedSpeedAndETA)")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Spacer()
                        if active.isPaused {
                            Button("Resume") { downloadManager.startDownload(file: file) }
                                .font(.caption.weight(.bold))
                        } else {
                            Button("Pause") { downloadManager.pauseDownload(key: file.id) }
                                .font(.caption.weight(.bold))
                        }
                    }
                }
            } else if let installed = downloadManager.installedModels.first(where: { $0.id == file.id }) {
                HStack {
                    Label("Downloaded", systemImage: "checkmark.seal.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.green)
                    Spacer()
                    if file.isGGUF {
                        Button {
                            onLoadInstalled(installed)
                        } label: {
                            Text("Load & Chat")
                                .font(.caption.weight(.bold))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(Color.green)
                                .foregroundStyle(.black)
                                .clipShape(Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                }
            } else {
                Button {
                    downloadManager.startDownload(file: file)
                } label: {
                    HStack {
                        Image(systemName: "arrow.down.circle.fill")
                        Text("Download from Hugging Face")
                    }
                    .font(.caption.weight(.bold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
                    .background(Color.blue)
                    .foregroundStyle(.white)
                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.vertical, 4)
    }
}
