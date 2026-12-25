import Foundation

/// User-selectable mode override; defaults to `.auto` which classifies every prompt automatically.
enum InferenceTaskMode: String, CaseIterable, Codable, Identifiable, Sendable {
    case auto = "Auto-Tune"
    case productionCoding = "Production Code"
    case accurateKnowledge = "Clear & Accurate"
    case deepReasoning = "Deep Reasoning"

    var id: String { rawValue }

    var iconName: String {
        switch self {
        case .auto: return "wand.and.stars"
        case .productionCoding: return "chevron.left.forwardslash.chevron.right"
        case .accurateKnowledge: return "checkmark.shield.fill"
        case .deepReasoning: return "brain.head.profile"
        }
    }
}

enum ResolvedTaskProfile: String, Codable, Sendable {
    case productionCoding = "Production Coding"
    case accurateKnowledge = "Clear & Accurate"
    case deepReasoning = "Verified Reasoning"

    var badgeTitle: String {
        switch self {
        case .productionCoding:
            return "Production Coding • Complete Code • Max Tokens"
        case .accurateKnowledge:
            return "Anti-Hallucination • High Clarity • Max Tokens"
        case .deepReasoning:
            return "Step-by-Step Verification • Max Tokens"
        }
    }
}

/// Fast on-device classifier that detects coding tasks, debugging requests, reasoning tasks, or factual queries.
enum TaskClassifier {
    private static let strongCodeIndicators: [String] = [
        "```", "func ", "def ", "class ", "struct ", "enum ", "protocol ",
        "interface ", "import ", "#include", "public static", "async ", "await ",
        "const ", "let ", "var ", "return ", "select ", "insert into", "create table",
        "dockerfile", "package.json", "project.yml", "github action", "xcodebuild",
        "swiftui", "fastapi", "nextjs", "react", "typescript", "javascript",
        "python", "golang", "rust", "kotlin", "c++", "csharp", "c#", "sql", "regex",
        "powershell", "bash script", "shell script", "html", "css", "tailwind"
    ]

    private static let codingIntentPhrases: [String] = [
        "write code", "write a script", "write a function", "write an app",
        "build an app", "build a ", "create a function", "create an api",
        "create a script", "implement ", "refactor", "debug", "fix this bug",
        "fix the error", "stack trace", "compile error", "syntax error",
        "production ready", "complete code", "unit test", "rest api", "graphql",
        "endpoint", "algorithm", "data structure", "cli tool", "component",
        "full code", "source code", "code for"
    ]

    private static let reasoningIndicators: [String] = [
        "prove ", "derive ", "step by step", "calculate", "solve ", "equation",
        "probability", "architecture trade-off", "compare and contrast",
        "analyze the root cause", "mathematical", "theorem", "logic puzzle"
    ]

    static func classify(prompt: String, recentHistory: [String] = [], modeOverride: InferenceTaskMode = .auto) -> ResolvedTaskProfile {
        switch modeOverride {
        case .productionCoding:
            return .productionCoding
        case .accurateKnowledge:
            return .accurateKnowledge
        case .deepReasoning:
            return .deepReasoning
        case .auto:
            break
        }

        let lower = prompt.lowercased()

        var codeScore = 0
        for token in strongCodeIndicators where lower.contains(token) {
            codeScore += 2
        }
        for phrase in codingIntentPhrases where lower.contains(phrase) {
            codeScore += 3
        }

        // Check code punctuation density (braces, semicolons, arrows)
        let symbolCount = prompt.filter { "{};()=>[]".contains($0) }.count
        if symbolCount >= 6 {
            codeScore += 2
        }

        // Carry coding continuity for follow-up turns like "now add error handling" or "complete the rest"
        if codeScore < 3, let lastMsg = recentHistory.last?.lowercased() {
            let followUpPhrases = [
                "add ", "update ", "fix ", "modify ", "change ", "continue",
                "complete ", "make it ", "optimize ", "include ", "rewrite"
            ]
            let isFollowUp = followUpPhrases.contains { lower.contains($0) }
            if isFollowUp && (lastMsg.contains("```") || strongCodeIndicators.contains(where: { lastMsg.contains($0) })) {
                codeScore += 3
            }
        }

        if codeScore >= 3 {
            return .productionCoding
        }

        var reasoningScore = 0
        for indicator in reasoningIndicators where lower.contains(indicator) {
            reasoningScore += 2
        }
        if reasoningScore >= 2 {
            return .deepReasoning
        }

        return .accurateKnowledge
    }
}
