import SwiftUI

enum AppTab: Hashable {
    case chat
    case huggingFace
    case models
    case memory
}

struct RootTabView: View {
    @EnvironmentObject private var downloadManager: ModelDownloadManager
    @EnvironmentObject private var memoryVault: MemoryVault
    @State private var selectedTab: AppTab = .chat

    var body: some View {
        TabView(selection: $selectedTab) {
            ChatScreen(switchToHubAction: { selectedTab = .huggingFace })
                .tabItem {
                    Label("Chat", systemImage: "bubble.left.and.text.bubble.right.fill")
                }
                .tag(AppTab.chat)

            HuggingFaceExplorerScreen(onModelLoaded: { selectedTab = .chat })
                .tabItem {
                    Label("Hugging Face", systemImage: "globe.americas.fill")
                }
                .badge(downloadManager.activeDownloads.count)
                .tag(AppTab.huggingFace)

            ModelsAndTuningScreen(
                openHubAction: { selectedTab = .huggingFace },
                openChatAction: { selectedTab = .chat }
            )
            .tabItem {
                Label("Models & Tune", systemImage: "cpu.fill")
            }
            .tag(AppTab.models)

            MemoryAndSettingsScreen()
                .tabItem {
                    Label("Memory", systemImage: "brain")
                }
                .tag(AppTab.memory)
        }
        .tint(Color(red: 0.24, green: 0.56, blue: 0.98))
    }
}
