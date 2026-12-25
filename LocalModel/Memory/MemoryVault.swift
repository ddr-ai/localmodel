import Foundation

enum MemoryCategory: String, CaseIterable, Codable, Identifiable, Sendable {
    case pinnedRule = "Pinned Rule"
    case codingStack = "Coding Stack"
    case projectFact = "Project Context"
    case userPreference = "User Preference"
    case personalContext = "Personal Fact"

    var id: String { rawValue }

    var iconName: String {
        switch self {
        case .pinnedRule: return "pin.fill"
        case .codingStack: return "terminal.fill"
        case .projectFact: return "folder.fill.badge.gearshape"
        case .userPreference: return "slider.horizontal.3"
        case .personalContext: return "person.text.rectangle.fill"
        }
    }
}

struct MemoryEntry: Identifiable, Codable, Hashable, Sendable {
    let id: UUID
    var title: String
    var content: String
    var category: MemoryCategory
    var keywords: [String]
    var isPinned: Bool
    var isEnabled: Bool
    let createdAt: Date
    var lastReferencedAt: Date?
    var referenceCount: Int

    init(
        id: UUID = UUID(),
        title: String,
        content: String,
        category: MemoryCategory,
        keywords: [String] = [],
        isPinned: Bool = false,
        isEnabled: Bool = true,
        createdAt: Date = Date(),
        lastReferencedAt: Date? = nil,
        referenceCount: Int = 0
    ) {
        self.id = id
        self.title = title
        self.content = content
        self.category = category
        self.keywords = keywords.isEmpty ? MemoryVault.extractKeywords(from: "\(title) \(content)") : keywords
        self.isPinned = isPinned
        self.isEnabled = isEnabled
        self.createdAt = createdAt
        self.lastReferencedAt = lastReferencedAt
        self.referenceCount = referenceCount
    }
}

struct RetrievedMemoryPackage: Sendable {
    let formattedBlock: String
    let referencedEntries: [MemoryEntry]
}

/// Persistent cross-session, cross-model memory vault that automatically extracts, stores, and retrieves relevant facts.
@MainActor
final class MemoryVault: ObservableObject {
    static let shared = MemoryVault()

    @Published private(set) var entries: [MemoryEntry] = []
    @Published var autoExtractEnabled: Bool = true {
        didSet { UserDefaults.standard.set(autoExtractEnabled, forKey: "memory_auto_extract") }
    }

    nonisolated private static var storageURL: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        try? FileManager.default.createDirectory(at: support, withIntermediateDirectories: true)
        return support.appendingPathComponent("MemoryVault.json")
    }

    nonisolated private static let stopWords: Set<String> = [
        "the", "and", "for", "that", "this", "with", "from", "have", "your", "what",
        "when", "where", "which", "will", "would", "could", "should", "about", "into",
        "please", "make", "give", "need", "want", "using", "used", "also", "just", "like",
        "some", "more", "than", "then", "them", "they", "there", "their", "been", "were"
    ]

    private init() {
        if UserDefaults.standard.object(forKey: "memory_auto_extract") != nil {
            self.autoExtractEnabled = UserDefaults.standard.bool(forKey: "memory_auto_extract")
        }
        load()
    }

    func addMemory(
        title: String,
        content: String,
        category: MemoryCategory,
        isPinned: Bool = false
    ) {
        let cleanContent = content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanContent.isEmpty else { return }
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? Self.summarizeTitle(from: cleanContent)
            : title.trimmingCharacters(in: .whitespacesAndNewlines)

        // Deduplicate near-identical facts
        if let idx = entries.firstIndex(where: {
            $0.content.caseInsensitiveCompare(cleanContent) == .orderedSame ||
            $0.title.caseInsensitiveCompare(cleanTitle) == .orderedSame
        }) {
            entries[idx].content = cleanContent
            entries[idx].category = category
            entries[idx].isPinned = entries[idx].isPinned || isPinned
            entries[idx].keywords = Self.extractKeywords(from: "\(cleanTitle) \(cleanContent)")
            save()
            return
        }

        let entry = MemoryEntry(
            title: cleanTitle,
            content: cleanContent,
            category: category,
            isPinned: isPinned
        )
        entries.insert(entry, at: 0)
        save()
    }

    func updateMemory(_ updated: MemoryEntry) {
        guard let idx = entries.firstIndex(where: { $0.id == updated.id }) else { return }
        var copy = updated
        copy.keywords = Self.extractKeywords(from: "\(updated.title) \(updated.content)")
        entries[idx] = copy
        save()
    }

    func togglePinned(_ entry: MemoryEntry) {
        guard let idx = entries.firstIndex(where: { $0.id == entry.id }) else { return }
        entries[idx].isPinned.toggle()
        save()
    }

    func toggleEnabled(_ entry: MemoryEntry) {
        guard let idx = entries.firstIndex(where: { $0.id == entry.id }) else { return }
        entries[idx].isEnabled.toggle()
        save()
    }

    func deleteMemory(_ entry: MemoryEntry) {
        entries.removeAll { $0.id == entry.id }
        save()
    }

    func clearAllMemories() {
        entries.removeAll()
        save()
    }

    /// Retrieves relevant pinned and keyword/context-matched memories within a safe character budget and records references.
    func retrieveRelevantMemories(forPrompt prompt: String, recentContext: String = "", maxCharacters: Int = 1800) -> RetrievedMemoryPackage {
        let active = entries.filter { $0.isEnabled }
        guard !active.isEmpty else {
            return RetrievedMemoryPackage(formattedBlock: "", referencedEntries: [])
        }

        let queryTokens = Set(Self.extractKeywords(from: "\(prompt) \(recentContext)"))

        let scored: [(entry: MemoryEntry, score: Double)] = active.map { entry in
            var score: Double = entry.isPinned ? 100.0 : 0.0
            let entryTokens = Set(entry.keywords)
            let overlap = queryTokens.intersection(entryTokens).count
            score += Double(overlap) * 12.0

            // Substring match bonus for technical names/identifiers
            let lowerPrompt = prompt.lowercased()
            for kw in entry.keywords where kw.count >= 4 && lowerPrompt.contains(kw) {
                score += 6.0
            }

            // Coding queries automatically pull Coding Stack & Project Facts
            let isCodingPrompt = TaskClassifier.classify(prompt: prompt) == .productionCoding
            if isCodingPrompt && (entry.category == .codingStack || entry.category == .projectFact) {
                score += 8.0
            }

            // Personal/general context slightly boosted so user identity & preferences stay present
            if entry.category == .personalContext || entry.category == .userPreference {
                score += 4.5
            }

            // Recency tie-breaker
            let ageDays = max(0.0, Date().timeIntervalSince(entry.createdAt) / 86_400.0)
            score += max(0.0, 3.0 - min(3.0, ageDays * 0.1))

            return (entry, score)
        }
        .filter { $0.score >= 4.0 }
        .sorted { $0.score > $1.score }

        var selected: [MemoryEntry] = []
        var lines: [String] = []
        var usedChars = 0

        for candidate in scored {
            let line = "- [\(candidate.entry.category.rawValue)] \(candidate.entry.content)"
            if usedChars + line.count > maxCharacters && !selected.isEmpty {
                break
            }
            selected.append(candidate.entry)
            lines.append(line)
            usedChars += line.count + 1
            if selected.count >= 10 {
                break
            }
        }

        // Update reference telemetry
        if !selected.isEmpty {
            let now = Date()
            let ids = Set(selected.map(\.id))
            for idx in entries.indices where ids.contains(entries[idx].id) {
                entries[idx].lastReferencedAt = now
                entries[idx].referenceCount += 1
            }
            save()
        }

        return RetrievedMemoryPackage(
            formattedBlock: lines.joined(separator: "\n"),
            referencedEntries: selected
        )
    }

    /// Automatically extracts durable user preferences, coding stacks, project facts, and explicit "remember" directives.
    func extractAndStoreMemories(fromUserMessage userText: String) {
        guard autoExtractEnabled else { return }
        let sentences = userText
            .components(separatedBy: CharacterSet(charactersIn: ".\n!?"))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { $0.count >= 10 && $0.count <= 260 }

        let explicitTriggers: [(prefix: String, category: MemoryCategory, pin: Bool)] = [
            ("remember that ", .pinnedRule, true),
            ("remember: ", .pinnedRule, true),
            ("please remember ", .pinnedRule, true),
            ("save to memory ", .pinnedRule, true),
            ("keep in mind ", .pinnedRule, true),
            ("always use ", .codingStack, true),
            ("never use ", .pinnedRule, true),
            ("my name is ", .personalContext, true),
            ("i am building ", .projectFact, false),
            ("i'm building ", .projectFact, false),
            ("our project uses ", .codingStack, false),
            ("my project uses ", .codingStack, false),
            ("my tech stack is ", .codingStack, false),
            ("my stack is ", .codingStack, false),
            ("i prefer ", .userPreference, false),
            ("i work with ", .codingStack, false)
        ]

        for sentence in sentences {
            let lower = sentence.lowercased()
            // Ignore questions
            if lower.hasPrefix("what ") || lower.hasPrefix("how ") || lower.hasPrefix("why ") || lower.hasPrefix("can you ") || lower.hasPrefix("do you ") {
                continue
            }

            for rule in explicitTriggers {
                if let range = lower.range(of: rule.prefix) {
                    let extractedFact: String
                    if rule.prefix.contains("remember") || rule.prefix.contains("save to memory") || rule.prefix.contains("keep in mind") {
                        let startIdx = sentence.index(sentence.startIndex, offsetBy: lower.distance(from: lower.startIndex, to: range.upperBound))
                        extractedFact = String(sentence[startIdx...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    } else {
                        extractedFact = sentence
                    }
                    if extractedFact.count >= 6 {
                        addMemory(
                            title: Self.summarizeTitle(from: extractedFact),
                            content: extractedFact,
                            category: rule.category,
                            isPinned: rule.pin
                        )
                    }
                    break
                }
            }
        }
    }

    nonisolated static func extractKeywords(from text: String) -> [String] {
        let tokens = text
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 3 && !stopWords.contains($0) }
        var seen = Set<String>()
        var unique: [String] = []
        for tok in tokens where !seen.contains(tok) {
            seen.insert(tok)
            unique.append(tok)
        }
        return Array(unique.prefix(24))
    }

    nonisolated private static func summarizeTitle(from content: String) -> String {
        let words = content.split(separator: " ").prefix(6).joined(separator: " ")
        return words.count < content.count ? "\(words)…" : words
    }

    private func load() {
        guard let data = try? Data(contentsOf: Self.storageURL),
              let decoded = try? JSONDecoder().decode([MemoryEntry].self, from: data) else {
            return
        }
        self.entries = decoded
    }

    private func save() {
        if let data = try? JSONEncoder().encode(entries) {
            try? data.write(to: Self.storageURL, options: .atomic)
        }
    }
}
