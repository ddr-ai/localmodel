import Foundation

/// Real-time streaming guard that stops leaked stop tokens, self-conversation turns, and degenerate repetition loops.
enum RepetitionGuard {
    enum Verdict: Equatable, Sendable {
        case ok
        case stopAndTrim(cleanedText: String, reason: String)
    }

    static func evaluate(currentText: String, stopSequences: [String]) -> Verdict {
        guard !currentText.isEmpty else { return .ok }

        // 1. Check explicit stop sequences (including role boundary leaks)
        for stop in stopSequences where !stop.isEmpty {
            if let range = currentText.range(of: stop) {
                let trimmed = String(currentText[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                return .stopAndTrim(cleanedText: trimmed, reason: "Reached stop sequence")
            }
        }

        // 2. Check leaked plain-text multi-turn hallucination markers ("\nUser:", "\nHuman:")
        let roleLeaks = ["\nUser:", "\nHuman:", "\n### User:", "\n[INST]"]
        for leak in roleLeaks {
            if let range = currentText.range(of: leak) {
                let trimmed = String(currentText[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                return .stopAndTrim(cleanedText: trimmed, reason: "Prevented simulated user turn")
            }
        }

        // Only run phrase/block loop detection once we have sufficient characters
        let count = currentText.count
        guard count >= 120 else { return .ok }

        // 3. Detect immediate tail substring repetition (e.g. a 20..180 char phrase repeated 4x back-to-back at the end)
        let tailWindow = String(currentText.suffix(760))
        let tailChars = Array(tailWindow)
        let n = tailChars.count

        if n >= 80 {
            let maxPeriod = min(180, n / 4)
            if maxPeriod >= 18 {
                for period in 18...maxPeriod {
                    let seg1 = tailChars[(n - period)..<n]
                    // Skip pure whitespace/indentation lines in code
                    if seg1.allSatisfy({ $0.isWhitespace || $0 == "-" || $0 == "=" || $0 == "*" }) {
                        continue
                    }
                    let seg2 = tailChars[(n - 2 * period)..<(n - period)]
                    guard seg1.elementsEqual(seg2) else { continue }
                    let seg3 = tailChars[(n - 3 * period)..<(n - 2 * period)]
                    guard seg1.elementsEqual(seg3) else { continue }
                    let seg4 = tailChars[(n - 4 * period)..<(n - 3 * period)]
                    if seg1.elementsEqual(seg4) {
                        // Trim 3 redundant copies so only the first clean occurrence remains
                        let dropCount = 3 * period
                        let cleaned = String(currentText.dropLast(dropCount)).trimmingCharacters(in: .whitespacesAndNewlines)
                        return .stopAndTrim(cleanedText: cleaned, reason: "Halted repetitive phrase loop")
                    }
                }
            }
        }

        // 4. Detect identical non-trivial paragraph repetition (same >=48 char paragraph repeated 3 times)
        let paragraphs = currentText
            .components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { $0.count >= 48 }
        if paragraphs.count >= 3 {
            let pCount = paragraphs.count
            let lastP = paragraphs[pCount - 1]
            if paragraphs[pCount - 2] == lastP && paragraphs[pCount - 3] == lastP {
                if let lastRange = currentText.range(of: lastP, options: .backwards) {
                    let prefix = String(currentText[..<lastRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    if let secondRange = prefix.range(of: lastP, options: .backwards) {
                        let cleaned = String(prefix[..<secondRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                        return .stopAndTrim(cleanedText: cleaned, reason: "Halted repeated paragraph loop")
                    }
                }
            }
        }

        return .ok
    }
}

/// Inspects coding task responses to verify completeness (closed Markdown code fences, balanced blocks, no mid-line cutoff).
enum CodeCompletenessGuard {
    struct Assessment: Equatable, Sendable {
        let isComplete: Bool
        let hasUnclosedCodeFence: Bool
        let containsPlaceholderWarning: Bool
        let reason: String?
    }

    static func assess(text: String, hitTokenCeiling: Bool) -> Assessment {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return Assessment(isComplete: true, hasUnclosedCodeFence: false, containsPlaceholderWarning: false, reason: nil)
        }

        // Count triple-backtick code fences
        let lines = trimmed.components(separatedBy: .newlines)
        let fenceLines = lines.filter { $0.trimmingCharacters(in: .whitespaces).hasPrefix("```") }
        let unclosedFence = (fenceLines.count % 2) != 0

        let lower = trimmed.lowercased()
        let placeholderPatterns = [
            "// ... rest of",
            "# ... rest of",
            "/* ... rest of",
            "// todo: implement",
            "# todo: implement"
        ]
        let hasPlaceholder = placeholderPatterns.contains { lower.contains($0) }

        if unclosedFence {
            return Assessment(
                isComplete: false,
                hasUnclosedCodeFence: true,
                containsPlaceholderWarning: hasPlaceholder,
                reason: "Code block ended before closing fence — auto-continuing from exact cursor."
            )
        }

        if hitTokenCeiling {
            return Assessment(
                isComplete: false,
                hasUnclosedCodeFence: false,
                containsPlaceholderWarning: hasPlaceholder,
                reason: "Reached context window boundary — tap Continue Generation to finish remaining code."
            )
        }

        return Assessment(
            isComplete: true,
            hasUnclosedCodeFence: false,
            containsPlaceholderWarning: hasPlaceholder,
            reason: hasPlaceholder ? "Detected placeholder comment; you can ask to expand omitted sections." : nil
        )
    }
}
