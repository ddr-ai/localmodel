import Foundation

struct HFRepositorySummary: Identifiable, Codable, Hashable, Sendable {
    let id: String
    let author: String?
    let downloads: Int?
    let likes: Int?
    let pipelineTag: String?
    let tags: [String]?
    let lastModified: String?
    let isPrivate: Bool?
    let isGated: Bool

    var displayName: String {
        id.components(separatedBy: "/").last ?? id
    }

    var ownerName: String {
        if let author, !author.isEmpty { return author }
        let parts = id.components(separatedBy: "/")
        return parts.count > 1 ? parts[0] : "huggingface"
    }

    var hasGGUFTag: Bool {
        let lowerId = id.lowercased()
        if lowerId.contains("gguf") { return true }
        return (tags ?? []).contains { $0.lowercased() == "gguf" }
    }

    var isCodingFocused: Bool {
        let haystack = ([id] + (tags ?? [])).joined(separator: " ").lowercased()
        return haystack.contains("code") || haystack.contains("coder") || haystack.contains("starcoder") || haystack.contains("codestral") || haystack.contains("deepseek-coder")
    }

    enum CodingKeys: String, CodingKey {
        case id
        case author
        case downloads
        case likes
        case pipelineTag = "pipeline_tag"
        case tags
        case lastModified
        case isPrivate = "private"
        case gated
    }

    init(
        id: String,
        author: String? = nil,
        downloads: Int? = nil,
        likes: Int? = nil,
        pipelineTag: String? = nil,
        tags: [String]? = nil,
        lastModified: String? = nil,
        isPrivate: Bool? = nil,
        isGated: Bool = false
    ) {
        self.id = id
        self.author = author
        self.downloads = downloads
        self.likes = likes
        self.pipelineTag = pipelineTag
        self.tags = tags
        self.lastModified = lastModified
        self.isPrivate = isPrivate
        self.isGated = isGated
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.author = try container.decodeIfPresent(String.self, forKey: .author)
        self.downloads = try container.decodeIfPresent(Int.self, forKey: .downloads)
        self.likes = try container.decodeIfPresent(Int.self, forKey: .likes)
        self.pipelineTag = try container.decodeIfPresent(String.self, forKey: .pipelineTag)
        self.tags = try container.decodeIfPresent([String].self, forKey: .tags)
        self.lastModified = try container.decodeIfPresent(String.self, forKey: .lastModified)
        self.isPrivate = try container.decodeIfPresent(Bool.self, forKey: .isPrivate)

        // HF returns `gated` either as Bool or String ("auto", "manual")
        if let boolVal = try? container.decode(Bool.self, forKey: .gated) {
            self.isGated = boolVal
        } else if let strVal = try? container.decode(String.self, forKey: .gated) {
            self.isGated = !strVal.isEmpty && strVal != "false"
        } else {
            self.isGated = false
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encodeIfPresent(author, forKey: .author)
        try container.encodeIfPresent(downloads, forKey: .downloads)
        try container.encodeIfPresent(likes, forKey: .likes)
        try container.encodeIfPresent(pipelineTag, forKey: .pipelineTag)
        try container.encodeIfPresent(tags, forKey: .tags)
        try container.encodeIfPresent(lastModified, forKey: .lastModified)
        try container.encodeIfPresent(isPrivate, forKey: .isPrivate)
        try container.encode(isGated, forKey: .gated)
    }
}

struct HFModelFile: Identifiable, Codable, Hashable, Sendable {
    var id: String { "\(repoId)/\(rfilename)" }
    let repoId: String
    let rfilename: String
    let sizeBytes: Int64

    var fileName: String {
        (rfilename as NSString).lastPathComponent
    }

    var isGGUF: Bool {
        rfilename.lowercased().hasSuffix(".gguf")
    }

    var isSplitShard: Bool {
        // Matches e.g. -00001-of-00003.gguf (skip multi-part unless part 1 or warn user)
        let pattern = #"-\d{5}-of-\d{5}\.gguf$"#
        return rfilename.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
    }

    var isVocabularyOrMMProj: Bool {
        let lower = fileName.lowercased()
        return lower.contains("mmproj") || lower.hasPrefix("ggml-vocab")
    }

    var quantizationBadge: String {
        let upper = fileName.uppercased()
        let knownQuants = [
            "IQ4_NL", "IQ4_XS", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_XS",
            "Q4_K_M", "Q4_K_S", "Q4_K_L", "Q5_K_M", "Q5_K_S", "Q5_K_L",
            "Q6_K_L", "Q6_K", "Q8_0", "Q3_K_M", "Q3_K_L", "Q3_K_S",
            "Q2_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "BF16", "F16", "F32"
        ]
        for q in knownQuants where upper.contains(q) {
            return q
        }
        return isGGUF ? "GGUF" : (fileName as NSString).pathExtension.uppercased()
    }

    var qualityNote: String {
        switch quantizationBadge {
        case "Q4_K_M", "IQ4_NL", "IQ4_XS":
            return "Recommended balance of accuracy & RAM speed"
        case "Q5_K_M", "Q5_K_S":
            return "Higher precision • ideal for coding & factual tasks"
        case "Q6_K", "Q6_K_L", "Q8_0":
            return "Near-lossless precision • higher RAM footprint"
        case "Q3_K_M", "Q3_K_L", "IQ3_M":
            return "Aggressive compression • fits larger parameter models"
        case "F16", "BF16", "F32":
            return "Unquantized full weights • high memory usage"
        default:
            return "On-device model artifact"
        }
    }

    var downloadURL: URL {
        var components = URLComponents()
        components.scheme = "https"
        components.host = "huggingface.co"
        let encodedRepo = repoId
            .split(separator: "/")
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        let encodedFile = rfilename
            .split(separator: "/")
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        components.percentEncodedPath = "/\(encodedRepo)/resolve/main/\(encodedFile)"
        components.queryItems = [URLQueryItem(name: "download", value: "true")]
        return components.url ?? URL(string: "https://huggingface.co/\(repoId)/resolve/main/\(rfilename)")!
    }

    var formattedSize: String {
        guard sizeBytes > 0 else { return "Size unknown" }
        return ByteCountFormatter.string(fromByteCount: sizeBytes, countStyle: .file)
    }
}

enum HFSortOrder: String, CaseIterable, Identifiable, Sendable {
    case downloads = "downloads"
    case likes = "likes"
    case trending = "trendingScore"
    case modified = "lastModified"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .downloads: return "Most Downloaded"
        case .likes: return "Most Liked"
        case .trending: return "Trending"
        case .modified: return "Recently Updated"
        }
    }
}

enum HFCategoryFilter: String, CaseIterable, Identifiable, Sendable {
    case featured = "Featured for 14 Pro Max"
    case coding = "Coding"
    case general = "General & Chat"
    case reasoning = "Reasoning"
    case anyHub = "All Hugging Face"

    var id: String { rawValue }
}

enum HuggingFaceError: LocalizedError {
    case invalidRepositoryIdentifier
    case unauthorizedGatedModel(String)
    case httpError(Int, String)
    case networkFailure(String)

    var errorDescription: String? {
        switch self {
        case .invalidRepositoryIdentifier:
            return "Enter a valid Hugging Face repository ID (for example: Qwen/Qwen2.5-Coder-3B-Instruct-GGUF) or URL."
        case .unauthorizedGatedModel(let repo):
            return "Repository '\(repo)' is gated or private. Add your Hugging Face Access Token in Settings and ensure you accepted the model license on huggingface.co."
        case .httpError(let code, let detail):
            return "Hugging Face Hub returned HTTP \(code): \(detail)"
        case .networkFailure(let message):
            return "Connection to Hugging Face failed: \(message)"
        }
    }
}

/// Full Hugging Face Hub client supporting model search, direct repo/URL resolution, file tree inspection, and gated token auth.
actor HuggingFaceClient {
    static let shared = HuggingFaceClient()

    private let session: URLSession

    init() {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 30
        config.timeoutIntervalForResource = 120
        config.httpAdditionalHeaders = [
            "Accept": "application/json",
            "User-Agent": "LocalModel-iOS/1.0"
        ]
        self.session = URLSession(configuration: config)
    }

    /// Curated models verified to shine on iPhone 14 Pro Max (A16 Bionic, 6 GB unified RAM).
    static let featuredRepositories: [HFRepositorySummary] = [
        HFRepositorySummary(
            id: "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
            author: "Qwen",
            downloads: 420_000,
            likes: 890,
            pipelineTag: "text-generation",
            tags: ["gguf", "code", "qwen2", "coding", "recommended-14pm"]
        ),
        HFRepositorySummary(
            id: "Qwen/Qwen2.5-3B-Instruct-GGUF",
            author: "Qwen",
            downloads: 580_000,
            likes: 1_120,
            pipelineTag: "text-generation",
            tags: ["gguf", "chat", "qwen2", "accurate"]
        ),
        HFRepositorySummary(
            id: "bartowski/Llama-3.2-3B-Instruct-GGUF",
            author: "bartowski",
            downloads: 1_250_000,
            likes: 1_640,
            pipelineTag: "text-generation",
            tags: ["gguf", "llama", "instruct", "general"]
        ),
        HFRepositorySummary(
            id: "bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF",
            author: "bartowski",
            downloads: 290_000,
            likes: 510,
            pipelineTag: "text-generation",
            tags: ["gguf", "code", "fast", "qwen2"]
        ),
        HFRepositorySummary(
            id: "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
            author: "bartowski",
            downloads: 610_000,
            likes: 980,
            pipelineTag: "text-generation",
            tags: ["gguf", "reasoning", "deepseek", "math", "code"]
        ),
        HFRepositorySummary(
            id: "bartowski/gemma-2-2b-it-GGUF",
            author: "bartowski",
            downloads: 470_000,
            likes: 760,
            pipelineTag: "text-generation",
            tags: ["gguf", "gemma2", "clear", "instruct"]
        ),
        HFRepositorySummary(
            id: "bartowski/Llama-3.2-1B-Instruct-GGUF",
            author: "bartowski",
            downloads: 830_000,
            likes: 930,
            pipelineTag: "text-generation",
            tags: ["gguf", "llama", "ultra-fast"]
        ),
        HFRepositorySummary(
            id: "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
            author: "bartowski",
            downloads: 740_000,
            likes: 1_310,
            pipelineTag: "text-generation",
            tags: ["gguf", "code", "7B-IQ3/Q3-fit"]
        )
    ]

    /// Normalize a user input such as `https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/tree/main` into `bartowski/Llama-3.2-3B-Instruct-GGUF`.
    nonisolated static func normalizeRepoIdentifier(_ raw: String) -> String? {
        var cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return nil }

        if let url = URL(string: cleaned), let host = url.host?.lowercased(), host.contains("huggingface.co") {
            let parts = url.pathComponents.filter { $0 != "/" && !$0.isEmpty }
            if parts.count >= 2 {
                return "\(parts[0])/\(parts[1])"
            }
        }

        cleaned = cleaned.replacingOccurrences(of: "https://huggingface.co/", with: "")
        cleaned = cleaned.replacingOccurrences(of: "http://huggingface.co/", with: "")
        let parts = cleaned.split(separator: "/").map(String.init)
        if parts.count >= 2 {
            return "\(parts[0])/\(parts[1])"
        }
        return nil
    }

    func searchModels(
        query: String,
        category: HFCategoryFilter,
        sort: HFSortOrder,
        ggufOnly: Bool,
        limit: Int = 40
    ) async throws -> [HFRepositorySummary] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty && category == .featured {
            return Self.featuredRepositories
        }

        // If the user pasted a direct Hugging Face URL or exact owner/repo, fetch it directly first AND search around it
        if let exactRepo = Self.normalizeRepoIdentifier(trimmed), trimmed.contains("/") {
            if let exactSummary = try? await fetchRepositorySummary(repoId: exactRepo) {
                var results = [exactSummary]
                if let related = try? await performHubSearch(
                    searchQuery: exactSummary.displayName,
                    sort: sort,
                    ggufOnly: ggufOnly,
                    limit: 20
                ) {
                    for item in related where item.id.caseInsensitiveCompare(exactSummary.id) != .orderedSame {
                        results.append(item)
                    }
                }
                return results
            }
        }

        var effectiveQuery = trimmed
        if effectiveQuery.isEmpty {
            switch category {
            case .featured:
                return Self.featuredRepositories
            case .coding:
                effectiveQuery = "Coder Instruct"
            case .general:
                effectiveQuery = "Instruct"
            case .reasoning:
                effectiveQuery = "R1 Distill"
            case .anyHub:
                effectiveQuery = ""
            }
        } else if category == .coding && !effectiveQuery.lowercased().contains("code") {
            effectiveQuery += " coder"
        } else if category == .reasoning && !effectiveQuery.lowercased().contains("r1") && !effectiveQuery.lowercased().contains("reason") {
            effectiveQuery += " reasoning"
        }

        return try await performHubSearch(
            searchQuery: effectiveQuery,
            sort: sort,
            ggufOnly: ggufOnly && category != .anyHub,
            limit: limit
        )
    }

    private func performHubSearch(
        searchQuery: String,
        sort: HFSortOrder,
        ggufOnly: Bool,
        limit: Int
    ) async throws -> [HFRepositorySummary] {
        var components = URLComponents(string: "https://huggingface.co/api/models")!
        var items: [URLQueryItem] = [
            URLQueryItem(name: "sort", value: sort.rawValue),
            URLQueryItem(name: "direction", value: "-1"),
            URLQueryItem(name: "limit", value: String(limit)),
            URLQueryItem(name: "full", value: "true")
        ]
        if !searchQuery.isEmpty {
            items.append(URLQueryItem(name: "search", value: searchQuery))
        }
        if ggufOnly {
            items.append(URLQueryItem(name: "filter", value: "gguf"))
        }
        components.queryItems = items

        let data = try await authorizedGET(url: components.url!)
        return try JSONDecoder().decode([HFRepositorySummary].self, from: data)
    }

    func fetchRepositorySummary(repoId: String) async throws -> HFRepositorySummary {
        guard let normalized = Self.normalizeRepoIdentifier(repoId) else {
            throw HuggingFaceError.invalidRepositoryIdentifier
        }
        let encoded = normalized
            .split(separator: "/")
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        let url = URL(string: "https://huggingface.co/api/models/\(encoded)")!
        let data = try await authorizedGET(url: url, repoContext: normalized)
        return try JSONDecoder().decode(HFRepositorySummary.self, from: data)
    }

    /// Lists all downloadable files inside ANY Hugging Face repository with exact byte sizes.
    func listRepositoryFiles(repoId: String) async throws -> [HFModelFile] {
        guard let normalized = Self.normalizeRepoIdentifier(repoId) else {
            throw HuggingFaceError.invalidRepositoryIdentifier
        }
        let encoded = normalized
            .split(separator: "/")
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")

        // Primary endpoint: /api/models/{owner}/{repo}?blobs=true returns siblings with size + lfs.size
        let blobsURL = URL(string: "https://huggingface.co/api/models/\(encoded)?blobs=true")!
        let data = try await authorizedGET(url: blobsURL, repoContext: normalized)

        struct RepoDetailResponse: Decodable {
            struct Sibling: Decodable {
                struct LFSInfo: Decodable {
                    let size: Int64?
                }
                let rfilename: String
                let size: Int64?
                let lfs: LFSInfo?
            }
            let siblings: [Sibling]?
        }

        let decoded = try JSONDecoder().decode(RepoDetailResponse.self, from: data)
        var files: [HFModelFile] = (decoded.siblings ?? []).map { sib in
            let resolvedSize = sib.lfs?.size ?? sib.size ?? 0
            return HFModelFile(repoId: normalized, rfilename: sib.rfilename, sizeBytes: resolvedSize)
        }

        // Fallback to /tree/main?recursive=true if siblings had zero sizes
        let ggufsMissingSize = files.contains { $0.isGGUF && $0.sizeBytes == 0 }
        if files.isEmpty || ggufsMissingSize {
            if let treeURL = URL(string: "https://huggingface.co/api/models/\(encoded)/tree/main?recursive=true"),
               let treeData = try? await authorizedGET(url: treeURL, repoContext: normalized) {
                struct TreeEntry: Decodable {
                    struct LFS: Decodable { let size: Int64? }
                    let type: String?
                    let path: String
                    let size: Int64?
                    let lfs: LFS?
                }
                if let entries = try? JSONDecoder().decode([TreeEntry].self, from: treeData) {
                    files = entries
                        .filter { ($0.type ?? "file") == "file" }
                        .map { entry in
                            HFModelFile(
                                repoId: normalized,
                                rfilename: entry.path,
                                sizeBytes: entry.lfs?.size ?? entry.size ?? 0
                            )
                        }
                }
            }
        }

        // Sort GGUF runnable models first, ordered by recommended quantization & ascending size
        return files.sorted { lhs, rhs in
            if lhs.isGGUF != rhs.isGGUF {
                return lhs.isGGUF && !rhs.isGGUF
            }
            if lhs.isVocabularyOrMMProj != rhs.isVocabularyOrMMProj {
                return !lhs.isVocabularyOrMMProj
            }
            return Self.quantPriority(lhs) < Self.quantPriority(rhs)
        }
    }

    private static func quantPriority(_ file: HFModelFile) -> Int {
        switch file.quantizationBadge {
        case "Q4_K_M": return 0
        case "IQ4_XS", "IQ4_NL": return 1
        case "Q5_K_M": return 2
        case "Q5_K_S", "Q4_K_S": return 3
        case "Q6_K", "Q8_0": return 4
        case "Q3_K_M", "Q3_K_L", "IQ3_M": return 5
        default: return 10
        }
    }

    private func authorizedGET(url: URL, repoContext: String? = nil) async throws -> Data {
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        if let token = KeychainHelper.readHuggingFaceToken() {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                return data
            }
            if (200..<300).contains(http.statusCode) {
                return data
            }
            if http.statusCode == 401 || http.statusCode == 403 {
                throw HuggingFaceError.unauthorizedGatedModel(repoContext ?? url.path)
            }
            let body = String(data: data.prefix(240), encoding: .utf8) ?? "Unexpected response"
            throw HuggingFaceError.httpError(http.statusCode, body)
        } catch let hfErr as HuggingFaceError {
            throw hfErr
        } catch {
            throw HuggingFaceError.networkFailure(error.localizedDescription)
        }
    }
}
