import SwiftUI
import UIKit

/// Splits assistant output into clean prose blocks and production code cards with one-tap Copy Code.
struct MarkdownCodeRendererView: View {
    let rawText: String

    private enum Segment: Identifiable {
        case prose(id: Int, text: String)
        case code(id: Int, language: String, code: String)

        var id: Int {
            switch self {
            case .prose(let id, _): return id
            case .code(let id, _, _): return id
            }
        }
    }

    var body: some View {
        let segments = Self.parseSegments(from: rawText)
        VStack(alignment: .leading, spacing: 10) {
            ForEach(segments) { segment in
                switch segment {
                case .prose(_, let text):
                    ProseSegmentView(text: text)
                case .code(_, let lang, let code):
                    CodeBlockCardView(language: lang, code: code)
                }
            }
        }
    }

    private static func parseSegments(from input: String) -> [Segment] {
        var result: [Segment] = []
        let lines = input.components(separatedBy: "\n")
        var inCode = false
        var currentLang = ""
        var buffer: [String] = []
        var nextId = 0

        func flushProse() {
            let joined = buffer.joined(separator: "\n").trimmingCharacters(in: .newlines)
            if !joined.isEmpty {
                result.append(.prose(id: nextId, text: joined))
                nextId += 1
            }
            buffer.removeAll()
        }

        func flushCode() {
            let joined = buffer.joined(separator: "\n")
            result.append(.code(id: nextId, language: currentLang.isEmpty ? "code" : currentLang, code: joined))
            nextId += 1
            buffer.removeAll()
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if inCode {
                    flushCode()
                    inCode = false
                    currentLang = ""
                } else {
                    flushProse()
                    inCode = true
                    currentLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                }
            } else {
                buffer.append(line)
            }
        }

        if inCode {
            flushCode()
        } else {
            flushProse()
        }

        return result
    }
}

private struct ProseSegmentView: View {
    let text: String

    var body: some View {
        if let attributed = try? AttributedString(
            markdown: text,
            options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            Text(attributed)
                .font(.system(size: 16, weight: .regular))
                .foregroundStyle(.white.opacity(0.94))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            Text(text)
                .font(.system(size: 16, weight: .regular))
                .foregroundStyle(.white.opacity(0.94))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct CodeBlockCardView: View {
    let language: String
    let code: String
    @State private var didCopy = false

    private var lineCount: Int {
        max(1, code.components(separatedBy: "\n").count)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.left.forwardslash.chevron.right")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.cyan)
                    Text(language.uppercased())
                        .font(.caption.weight(.bold))
                        .foregroundStyle(.white.opacity(0.88))
                    Text("• \(lineCount) lines")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Spacer()

                Button {
                    UIPasteboard.general.string = code
                    withAnimation(.easeInOut(duration: 0.18)) {
                        didCopy = true
                    }
                    Task {
                        try? await Task.sleep(nanoseconds: 1_800_000_000)
                        await MainActor.run {
                            withAnimation { didCopy = false }
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: didCopy ? "checkmark" : "doc.on.doc")
                        Text(didCopy ? "Copied" : "Copy Code")
                    }
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(didCopy ? Color.green.opacity(0.25) : Color.white.opacity(0.10))
                    .foregroundStyle(didCopy ? .green : .white)
                    .clipShape(Capsule())
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color(red: 0.10, green: 0.13, blue: 0.20))

            Divider()
                .overlay(Color.white.opacity(0.08))

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(size: 13.5, weight: .regular, design: .monospaced))
                    .foregroundStyle(Color(red: 0.88, green: 0.94, blue: 1.0))
                    .textSelection(.enabled)
                    .padding(12)
            }
            .background(Color(red: 0.05, green: 0.07, blue: 0.12))
        }
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(Color.cyan.opacity(0.24), lineWidth: 1)
        )
    }
}
