import SwiftUI
import UniformTypeIdentifiers

struct ModelsAndTuningScreen: View {
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    @EnvironmentObject private var chatVM: ChatViewModel

    let openHubAction: () -> Void
    let openChatAction: () -> Void

    @State private var showFileImporter = false
    @State private var importError: String?

    private let hardware = DeviceHardwareProfile.current

    var body: some View {
        NavigationStack {
            List {
                activeEngineSection

                autoTuningGuaranteesSection

                installedModelsSection
            }
            .navigationTitle("Models & Auto-Tune")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        downloadManager.refreshDiskModels()
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showFileImporter = true
                    } label: {
                        Label("Import .gguf", systemImage: "folder.badge.plus")
                    }
                }
            }
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [UTType.data, UTType.item],
                allowsMultipleSelection: false
            ) { result in
                switch result {
                case .success(let urls):
                    if let first = urls.first {
                        do {
                            let imported = try downloadManager.importLocalGGUF(from: first)
                            Task { await chatVM.loadSelectedModel(imported) }
                        } catch {
                            importError = error.localizedDescription
                        }
                    }
                case .failure(let err):
                    importError = err.localizedDescription
                }
            }
            .alert("Import Notice", isPresented: Binding(
                get: { importError != nil },
                set: { if !$0 { importError = nil } }
            )) {
                Button("OK", role: .cancel) { importError = nil }
            } message: {
                Text(importError ?? "")
            }
        }
    }

    private var activeEngineSection: some View {
        Section("Active Metal Engine & Max-Token Allocation") {
            if let model = chatVM.activeModel,
               let meta = chatVM.activeMetadata,
               let alloc = chatVM.activeAllocation {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Label(model.displayTitle, systemImage: "checkmark.circle.fill")
                            .font(.subheadline.weight(.bold))
                            .foregroundStyle(.green)
                        Spacer()
                        Text(meta.architecture.uppercased())
                            .font(.caption2.weight(.bold))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.cyan.opacity(0.20))
                            .foregroundStyle(.cyan)
                            .clipShape(Capsule())
                    }

                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
                        GridRow {
                            Text("Parameters:")
                                .foregroundStyle(.secondary)
                            Text("\(meta.formattedParameters) (\(meta.quantizationDescription))")
                        }
                        GridRow {
                            Text("Model Trained Max:")
                                .foregroundStyle(.secondary)
                            Text("\(alloc.modelTrainedMaxContext) tokens")
                        }
                        GridRow {
                            Text("Allocated Max Ctx:")
                                .foregroundStyle(.secondary)
                            Text("\(alloc.targetContextWindow) tokens • \(alloc.kvCacheMode.rawValue)")
                                .foregroundStyle(.cyan)
                                .fontWeight(.semibold)
                        }
                        GridRow {
                            Text("Metal GPU Offload:")
                                .foregroundStyle(.secondary)
                            Text("Enabled (Flash Attention + A16 GPU)")
                        }
                        GridRow {
                            Text("Free Unified RAM:")
                                .foregroundStyle(.secondary)
                            Text(ByteCountFormatter.string(fromByteCount: Int64(DeviceHardwareProfile.availableMemoryBytes()), countStyle: .memory))
                        }
                    }
                    .font(.caption)

                    if let tuning = chatVM.lastAppliedTuning {
                        Divider()
                        Text("Last Applied Auto-Tune (\(tuning.taskProfile.rawValue)):")
                            .font(.caption.weight(.semibold))
                        Text("temp \(String(format: "%.2f", tuning.temperature)) • min_p \(String(format: "%.2f", tuning.minP)) • top_p \(String(format: "%.2f", tuning.topP)) • top_k \(tuning.topK) • repeat \(String(format: "%.2f", tuning.repeatPenalty)) • DRY \(String(format: "%.2f", tuning.dryMultiplier))")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.cyan)
                    }
                }
                .padding(.vertical, 4)
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Text("No AI model currently loaded in Metal memory.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    Button {
                        openHubAction()
                    } label: {
                        Label("Download a Model from Hugging Face", systemImage: "globe.americas.fill")
                            .font(.footnote.weight(.semibold))
                    }
                }
                .padding(.vertical, 4)
            }
        }
    }

    private var autoTuningGuaranteesSection: some View {
        Section("Automatic Quality & Coding Engine") {
            Label {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Anti-Repetition Stack (DRY + Penalties + Live Guard)")
                        .font(.footnote.weight(.semibold))
                    Text("Combines llama.cpp DRY n-gram sequence breaking, architecture-calibrated repeat penalties, and real-time phrase loop trimming.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            } icon: {
                Image(systemName: "repeat.circle.fill")
                    .foregroundStyle(.green)
            }

            Label {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Anti-Hallucination Precision (min_p + Native Templates)")
                        .font(.footnote.weight(.semibold))
                    Text("Uses embedded GGUF chat templates, min_p low-confidence tail truncation, low temperature, and strict truthfulness directives.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            } icon: {
                Image(systemName: "checkmark.shield.fill")
                    .foregroundStyle(.cyan)
            }

            Label {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Production-Ready Complete Code Mode")
                        .font(.footnote.weight(.semibold))
                    Text("Automatically detects coding tasks, lowers temp to 0.14, forbids TODO stubs, allocates full max tokens, and auto-continues unclosed code blocks.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            } icon: {
                Image(systemName: "chevron.left.forwardslash.chevron.right")
                    .foregroundStyle(.blue)
            }
        }
    }

    private var installedModelsSection: some View {
        Section("Downloaded Models (\(downloadManager.installedModels.count))") {
            if downloadManager.installedModels.isEmpty {
                Text("Downloaded Hugging Face models and imported .gguf files will appear here.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(downloadManager.installedModels) { model in
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(model.displayTitle)
                                .font(.subheadline.weight(.semibold))
                            Text("\(model.repoId) • \(model.quantization) • \(model.formattedSize)")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Text(hardware.evaluateModelFit(fileSizeBytes: model.sizeBytes).rawValue)
                                .font(.caption2)
                                .foregroundStyle(.cyan)
                        }
                        Spacer()
                        if chatVM.activeModel?.id == model.id {
                            Button("Active") {
                                openChatAction()
                            }
                            .font(.caption.weight(.bold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Color.green.opacity(0.24))
                            .foregroundStyle(.green)
                            .clipShape(Capsule())
                            .buttonStyle(.plain)
                        } else {
                            Button {
                                Task {
                                    await chatVM.loadSelectedModel(model)
                                    openChatAction()
                                }
                            } label: {
                                Text("Load")
                                    .font(.caption.weight(.bold))
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 6)
                                    .background(Color.blue)
                                    .foregroundStyle(.white)
                                    .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.vertical, 2)
                }
                .onDelete { offsets in
                    let targets = offsets.map { downloadManager.installedModels[$0] }
                    for target in targets {
                        downloadManager.deleteInstalledModel(target)
                    }
                }
            }
        }
    }
}
