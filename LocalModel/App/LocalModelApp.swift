import SwiftUI

@main
struct LocalModelApp: App {
    @StateObject private var chatVM = ChatViewModel.shared
    @StateObject private var downloadManager = ModelDownloadManager.shared
    @StateObject private var conversationStore = ConversationStore.shared
    @StateObject private var memoryVault = MemoryVault.shared

    var body: some Scene {
        WindowGroup {
            RootTabView()
                .environmentObject(chatVM)
                .environmentObject(downloadManager)
                .environmentObject(conversationStore)
                .environmentObject(memoryVault)
                .preferredColorScheme(.dark)
                .task {
                    await chatVM.autoLoadMostRecentModelIfNeeded()
                }
        }
    }
}
