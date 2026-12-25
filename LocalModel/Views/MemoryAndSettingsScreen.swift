import SwiftUI

struct MemoryAndSettingsScreen: View {
    @EnvironmentObject private var memoryVault: MemoryVault
    @EnvironmentObject private var chatVM: ChatViewModel

    @State private var searchQuery: String = ""
    @State private var showAddMemorySheet = false
    @State private var hfTokenInput: String = KeychainHelper.readHuggingFaceToken() ?? ""
    @State private var tokenSavedConfirmation = false

    private let hardware = DeviceHardwareProfile.current

    private var filteredMemories: [MemoryEntry] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return memoryVault.entries }
        return memoryVault.entries.filter {
            $0.title.lowercased().contains(q) ||
            $0.content.lowercased().contains(q) ||
            $0.category.rawValue.lowercased().contains(q)
        }
    }

    var body: some View {
        NavigationStack {
            List {
                memoryControlsSection

                savedMemoriesSection

                huggingFaceAuthSection

                deviceTelemetrySection
            }
            .navigationTitle("Memory & Settings")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $searchQuery, prompt: "Search saved memories…")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showAddMemorySheet = true
                    } label: {
                        Label("Add Memory", systemImage: "plus.circle.fill")
                    }
                }
            }
            .sheet(isPresented: $showAddMemorySheet) {
                AddMemorySheet()
            }
        }
    }

    private var memoryControlsSection: some View {
        Section {
            Toggle("Auto-Save Important Facts & Preferences", isOn: $memoryVault.autoExtractEnabled)
            Toggle("Auto-Continue Incomplete Coding Blocks", isOn: $chatVM.autoContinueCodingEnabled)
        } header: {
            Text("Intelligent Memory & Code Completeness")
        } footer: {
            Text("Saved memories persist on-device across every conversation and every Hugging Face model you load. Pinned memories are always included; other memories are recalled automatically when relevant.")
        }
    }

    private var savedMemoriesSection: some View {
        Section("Saved Memory Vault (\(filteredMemories.count))") {
            if filteredMemories.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("No saved memories yet.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    Text("Tip: Tell the chat \"Remember that I use Swift 6 and FastAPI\" or tap + to add pinned rules and project facts.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 4)
            } else {
                ForEach(filteredMemories) { entry in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Label(entry.category.rawValue, systemImage: entry.category.iconName)
                                .font(.caption2.weight(.bold))
                                .foregroundStyle(entry.isPinned ? .yellow : .cyan)

                            Spacer()

                            if entry.referenceCount > 0 {
                                Text("Referred \(entry.referenceCount)x")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }

                            Button {
                                memoryVault.togglePinned(entry)
                            } label: {
                                Image(systemName: entry.isPinned ? "pin.fill" : "pin.slash")
                                    .font(.caption)
                                    .foregroundStyle(entry.isPinned ? .yellow : .secondary)
                            }
                            .buttonStyle(.plain)

                            Button {
                                memoryVault.toggleEnabled(entry)
                            } label: {
                                Image(systemName: entry.isEnabled ? "checkmark.circle.fill" : "circle")
                                    .font(.caption)
                                    .foregroundStyle(entry.isEnabled ? .green : .secondary)
                            }
                            .buttonStyle(.plain)
                        }

                        Text(entry.title)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(entry.isEnabled ? .white : .secondary)

                        Text(entry.content)
                            .font(.caption)
                            .foregroundStyle(entry.isEnabled ? .white.opacity(0.85) : .secondary)
                    }
                    .padding(.vertical, 4)
                }
                .onDelete { offsets in
                    let targets = offsets.map { filteredMemories[$0] }
                    for target in targets {
                        memoryVault.deleteMemory(target)
                    }
                }
            }
        }
    }

    private var huggingFaceAuthSection: some View {
        Section {
            SecureField("hf_xxxxxxxxxxxxxxxxxxxxxxxx", text: $hfTokenInput)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()

            HStack {
                Button("Save Token to Keychain") {
                    KeychainHelper.saveHuggingFaceToken(hfTokenInput)
                    tokenSavedConfirmation = true
                    Task {
                        try? await Task.sleep(nanoseconds: 2_000_000_000)
                        await MainActor.run { tokenSavedConfirmation = false }
                    }
                }
                .font(.footnote.weight(.semibold))

                Spacer()

                if tokenSavedConfirmation {
                    Label("Saved", systemImage: "checkmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.green)
                } else if !hfTokenInput.isEmpty {
                    Button("Clear", role: .destructive) {
                        hfTokenInput = ""
                        KeychainHelper.deleteHuggingFaceToken()
                    }
                    .font(.caption)
                }
            }
        } header: {
            Text("Hugging Face Access Token (Optional)")
        } footer: {
            Text("Public models download without a token. Add a read-only Hugging Face token (hf_…) stored in iOS Keychain to download gated or private repositories such as Meta Llama or Gemma.")
        }
    }

    private var deviceTelemetrySection: some View {
        Section("Device Hardware Profile") {
            LabeledContent("Device", value: hardware.marketingName)
            LabeledContent("OS Runtime", value: hardware.osVersionString)
            LabeledContent("Unified Memory", value: String(format: "%.2f GB", hardware.totalRAMGiB))
            LabeledContent("Available Headroom", value: ByteCountFormatter.string(fromByteCount: Int64(DeviceHardwareProfile.availableMemoryBytes()), countStyle: .memory))
            LabeledContent("Optimal CPU Threads", value: "\(hardware.recommendedGenerationThreads) gen / \(hardware.recommendedBatchThreads) batch")
        }
    }
}

private struct AddMemorySheet: View {
    @EnvironmentObject private var memoryVault: MemoryVault
    @Environment(\.dismiss) private var dismiss

    @State private var title: String = ""
    @State private var content: String = ""
    @State private var category: MemoryCategory = .codingStack
    @State private var isPinned: Bool = true

    var body: some View {
        NavigationStack {
            Form {
                Section("Memory Details") {
                    TextField("Short Title (optional)", text: $title)
                    Picker("Category", selection: $category) {
                        ForEach(MemoryCategory.allCases) { cat in
                            Label(cat.rawValue, systemImage: cat.iconName)
                                .tag(cat)
                        }
                    }
                    Toggle("Always Pin to Every Model Prompt", isOn: $isPinned)
                }

                Section("Fact, Preference, or Coding Rule") {
                    TextEditor(text: $content)
                        .frame(minHeight: 120)
                }
            }
            .navigationTitle("Save New Memory")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Save") {
                        memoryVault.addMemory(
                            title: title,
                            content: content,
                            category: category,
                            isPinned: isPinned
                        )
                        dismiss()
                    }
                    .disabled(content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
    }
}
