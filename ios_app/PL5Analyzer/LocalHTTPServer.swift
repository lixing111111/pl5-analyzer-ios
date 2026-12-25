import Foundation
import Network

enum LocalServerError: LocalizedError {
    case failedToBind(String)
    case missingWebResources

    var errorDescription: String? {
        switch self {
        case .failedToBind(let detail):
            return "本地静态服务启动失败：\(detail)"
        case .missingWebResources:
            return "安装包缺少前端静态资源目录"
        }
    }
}

final class LocalHTTPServer {
    private let dataStore: DataStore
    private let upstreamFetcher: UpstreamFetcher
    private let webRoot: URL
    private let pyodideRoot: URL
    private let pythonRoot: URL

    private let queue = DispatchQueue(label: "com.wodshi.pl5analyzer.httpserver", attributes: .concurrent)
    private var listener: NWListener?
    private(set) var port: UInt16 = 0

    private static let mimeTypes: [String: String] = [
        "wasm": "application/wasm",
        "js": "application/javascript; charset=utf-8",
        "mjs": "application/javascript; charset=utf-8",
        "css": "text/css; charset=utf-8",
        "html": "text/html; charset=utf-8",
        "json": "application/json; charset=utf-8",
        "py": "text/plain; charset=utf-8",
        "whl": "application/octet-stream",
        "zip": "application/octet-stream",
        "xml": "application/xml; charset=utf-8",
        "csv": "text/csv; charset=utf-8",
        "svg": "image/svg+xml",
        "png": "image/png",
    ]

    init(dataStore: DataStore, upstreamFetcher: UpstreamFetcher = UpstreamFetcher(), bundle: Bundle = .main) throws {
        guard let web = DataStore.resolveBundleFolder(named: "web", in: bundle),
              let pyodide = DataStore.resolveBundleFolder(named: "pyodide", in: bundle),
              let py = DataStore.resolveBundleFolder(named: "pl5_python", in: bundle) else {
            throw LocalServerError.missingWebResources
        }
        self.dataStore = dataStore
        self.upstreamFetcher = upstreamFetcher
        self.webRoot = web
        self.pyodideRoot = pyodide
        self.pythonRoot = py
    }

    func start() throws -> UInt16 {
        if let existing = listener, port > 0 {
            _ = existing
            return port
        }

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)

        let newListener = try NWListener(using: params)
        let readySem = DispatchSemaphore(value: 0)
        var startError: Error?

        newListener.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                if let boundPort = newListener.port?.rawValue {
                    self?.port = boundPort
                }
                readySem.signal()
            case .failed(let err):
                startError = err
                readySem.signal()
            default:
                break
            }
        }

        newListener.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }

        newListener.start(queue: queue)
        let waitResult = readySem.wait(timeout: .now() + 5.0)
        if waitResult == .timedOut {
            newListener.cancel()
            throw LocalServerError.failedToBind("等待端口就绪超时")
        }
        if let err = startError {
            newListener.cancel()
            throw LocalServerError.failedToBind(err.localizedDescription)
        }
        guard port > 0 else {
            newListener.cancel()
            throw LocalServerError.failedToBind("未分配到有效本地端口")
        }

        self.listener = newListener
        return port
    }

    func stop() {
        listener?.cancel()
        listener = nil
        port = 0
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHTTPRequest(on: connection, buffer: Data())
    }

    private func receiveHTTPRequest(on connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }
            if error != nil {
                connection.cancel()
                return
            }

            var accumulated = buffer
            if let chunk = data, !chunk.isEmpty {
                accumulated.append(chunk)
            }

            if let headerEnd = accumulated.range(of: Data("\r\n\r\n".utf8)) {
                let headerData = accumulated[..<headerEnd.lowerBound]
                let bodyStart = headerEnd.upperBound
                guard let headerText = String(data: headerData, encoding: .utf8) else {
                    self.sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8))
                    return
                }
                let lines = headerText.components(separatedBy: "\r\n")
                guard let requestLine = lines.first else {
                    self.sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8))
                    return
                }
                let parts = requestLine.split(separator: " ", maxSplits: 2)
                guard parts.count >= 2 else {
                    self.sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain", body: Data("Bad Request".utf8))
                    return
                }

                let method = String(parts[0]).uppercased()
                let rawTarget = String(parts[1])
                let path = rawTarget.split(separator: "?", maxSplits: 1).first.map(String.init) ?? "/"

                var contentLength = 0
                for line in lines.dropFirst() {
                    if let colon = line.firstIndex(of: ":") {
                        let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                        if key == "content-length" {
                            let val = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                            contentLength = Int(val) ?? 0
                        }
                    }
                }

                let bodyReceived = accumulated.count - bodyStart
                if bodyReceived < contentLength && !isComplete {
                    self.receiveHTTPRequest(on: connection, buffer: accumulated)
                    return
                }

                let bodyData: Data
                if contentLength > 0 && bodyStart < accumulated.count {
                    let endIdx = min(accumulated.count, bodyStart + contentLength)
                    bodyData = accumulated.subdata(in: bodyStart..<endIdx)
                } else {
                    bodyData = Data()
                }

                self.routeRequest(method: method, path: path, body: bodyData, connection: connection)
                return
            }

            if isComplete || accumulated.count > 16 * 1024 * 1024 {
                connection.cancel()
                return
            }
            self.receiveHTTPRequest(on: connection, buffer: accumulated)
        }
    }

    private func routeRequest(method: String, path: String, body: Data, connection: NWConnection) {
        let decodedPath = path.removingPercentEncoding ?? path

        if method == "GET" && (decodedPath == "/" || decodedPath == "/index.html") {
            serveFile(at: webRoot.appendingPathComponent("index.html"), connection: connection)
            return
        }

        if decodedPath.hasPrefix("/ios/data/") {
            let filename = String(decodedPath.dropFirst("/ios/data/".count))
            if method == "GET" {
                do {
                    let data = try dataStore.readFile(named: filename)
                    let ext = (filename as NSString).pathExtension.lowercased()
                    let ctype = Self.mimeTypes[ext] ?? "application/octet-stream"
                    sendResponse(on: connection, status: 200, statusText: "OK", contentType: ctype, body: data)
                } catch DataStoreError.forbiddenFilename {
                    sendResponse(on: connection, status: 403, statusText: "Forbidden", contentType: "text/plain; charset=utf-8", body: Data("Forbidden".utf8))
                } catch {
                    sendResponse(on: connection, status: 404, statusText: "Not Found", contentType: "text/plain; charset=utf-8", body: Data(error.localizedDescription.utf8))
                }
                return
            }
            if method == "PUT" {
                do {
                    try dataStore.writeFile(named: filename, data: body)
                    sendResponse(on: connection, status: 200, statusText: "OK", contentType: "application/json", body: Data("{\"ok\":true}".utf8))
                } catch DataStoreError.forbiddenFilename {
                    sendResponse(on: connection, status: 403, statusText: "Forbidden", contentType: "text/plain; charset=utf-8", body: Data("Forbidden".utf8))
                } catch {
                    sendResponse(on: connection, status: 500, statusText: "Internal Server Error", contentType: "text/plain; charset=utf-8", body: Data(error.localizedDescription.utf8))
                }
                return
            }
        }

        if method == "GET" && decodedPath == "/ios/fetch-upstream" {
            Task {
                do {
                    let xmlData = try await self.upstreamFetcher.fetchLatestXML()
                    self.sendResponse(on: connection, status: 200, statusText: "OK", contentType: "application/xml; charset=utf-8", body: xmlData)
                } catch {
                    self.sendResponse(on: connection, status: 503, statusText: "Service Unavailable", contentType: "text/plain; charset=utf-8", body: Data(error.localizedDescription.utf8))
                }
            }
            return
        }

        if method == "GET" && decodedPath.hasPrefix("/ios/") {
            let rel = String(decodedPath.dropFirst("/ios/".count))
            serveSafeFile(relative: rel, under: webRoot, connection: connection)
            return
        }

        if method == "GET" && decodedPath.hasPrefix("/pyodide/") {
            let rel = String(decodedPath.dropFirst("/pyodide/".count))
            serveSafeFile(relative: rel, under: pyodideRoot, connection: connection)
            return
        }

        if method == "GET" && decodedPath.hasPrefix("/pl5_python/") {
            let rel = String(decodedPath.dropFirst("/pl5_python/".count))
            serveSafeFile(relative: rel, under: pythonRoot, connection: connection)
            return
        }

        sendResponse(on: connection, status: 404, statusText: "Not Found", contentType: "text/plain; charset=utf-8", body: Data("Not Found".utf8))
    }

    private func serveSafeFile(relative: String, under root: URL, connection: NWConnection) {
        guard !relative.isEmpty,
              !relative.contains(".."),
              !relative.hasPrefix("/") else {
            sendResponse(on: connection, status: 403, statusText: "Forbidden", contentType: "text/plain", body: Data("Forbidden".utf8))
            return
        }
        let target = root.appendingPathComponent(relative).standardizedFileURL
        guard target.path.hasPrefix(root.standardizedFileURL.path) else {
            sendResponse(on: connection, status: 403, statusText: "Forbidden", contentType: "text/plain", body: Data("Forbidden".utf8))
            return
        }
        serveFile(at: target, connection: connection)
    }

    private func serveFile(at fileURL: URL, connection: NWConnection) {
        guard FileManager.default.fileExists(atPath: fileURL.path),
              let data = try? Data(contentsOf: fileURL) else {
            sendResponse(on: connection, status: 404, statusText: "Not Found", contentType: "text/plain; charset=utf-8", body: Data("Not Found".utf8))
            return
        }
        let ext = fileURL.pathExtension.lowercased()
        let contentType = Self.mimeTypes[ext] ?? "application/octet-stream"
        sendResponse(on: connection, status: 200, statusText: "OK", contentType: contentType, body: data)
    }

    private func sendResponse(on connection: NWConnection, status: Int, statusText: String, contentType: String, body: Data) {
        let header =
            "HTTP/1.1 \(status) \(statusText)\r\n" +
            "Content-Type: \(contentType)\r\n" +
            "Content-Length: \(body.count)\r\n" +
            "Cache-Control: no-store\r\n" +
            "Connection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(body)

        connection.send(content: payload, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }
}
