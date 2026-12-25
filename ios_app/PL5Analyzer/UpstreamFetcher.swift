import Foundation

enum UpstreamFetchError: LocalizedError {
    case invalidURL
    case httpStatus(Int)
    case emptyPayload

    var errorDescription: String? {
        switch self {
        case .invalidURL:
            return "开奖数据源地址无效"
        case .httpStatus(let code):
            return "上游开奖接口返回 HTTP \(code)"
        case .emptyPayload:
            return "上游开奖接口返回空内容"
        }
    }
}

final class UpstreamFetcher {
    static let dataURLString = "https://kaijiang.500.com/static/info/kaijiang/xml/plw/list.xml"
    private static let userAgent =
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"

    private let session: URLSession

    init() {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 15
        config.timeoutIntervalForResource = 35
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.httpAdditionalHeaders = [
            "User-Agent": Self.userAgent,
            "Accept": "application/xml,text/xml,*/*;q=0.8",
        ]
        self.session = URLSession(configuration: config)
    }

    /// Fetches the latest XML records. Tries a 48KB Range prefix first (which covers ~150+ draws and avoids 64KB disconnects),
    /// then falls back to chunked Range assembly or full GET if needed.
    func fetchLatestXML() async throws -> Data {
        guard let url = URL(string: Self.dataURLString) else {
            throw UpstreamFetchError.invalidURL
        }

        // Fast path: 48KB Range prefix contains >150 recent <row .../> entries
        if let prefix = try? await fetchRange(url: url, start: 0, end: 49_151),
           prefix.count >= 512,
           Self.containsRowTag(prefix) {
            return prefix
        }

        // Fallback 1: Direct full GET
        do {
            var request = URLRequest(url: url)
            request.httpMethod = "GET"
            request.setValue("close", forHTTPHeaderField: "Connection")
            let (data, response) = try await session.data(for: request)
            if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                throw UpstreamFetchError.httpStatus(http.statusCode)
            }
            if !data.isEmpty, Self.containsRowTag(data) {
                return data
            }
        } catch {
            // Fall through to chunked Range assembly below
        }

        // Fallback 2: Chunked <48KB Range assembly
        let chunked = try await fetchChunked(url: url, chunkSize: 49_152, maxChunks: 4)
        guard !chunked.isEmpty else {
            throw UpstreamFetchError.emptyPayload
        }
        return chunked
    }

    private func fetchRange(url: URL, start: Int, end: Int) async throws -> Data {
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        request.setValue("bytes=\(start)-\(end)", forHTTPHeaderField: "Range")
        request.setValue("close", forHTTPHeaderField: "Connection")

        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw UpstreamFetchError.emptyPayload
        }
        guard http.statusCode == 200 || http.statusCode == 206 else {
            throw UpstreamFetchError.httpStatus(http.statusCode)
        }
        return data
    }

    private func fetchChunked(url: URL, chunkSize: Int, maxChunks: Int) async throws -> Data {
        var combined = Data()
        var start = 0
        for _ in 0..<maxChunks {
            let end = start + chunkSize - 1
            let part = try await fetchRange(url: url, start: start, end: end)
            if part.isEmpty {
                break
            }
            combined.append(part)
            if part.count < chunkSize {
                break
            }
            start += part.count
        }
        return combined
    }

    private static func containsRowTag(_ data: Data) -> Bool {
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) else {
            return false
        }
        return text.contains("<row")
    }
}
