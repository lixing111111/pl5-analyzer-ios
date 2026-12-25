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

/// Mutable chunked receive buffer to avoid O(N^2) CoW copies on multi-chunk PUT/POST bodies.
private final class ReceiveBuffer {
    private var chunks: [Data] = []
    private(set) var totalBytes: Int = 0
    var headerEndOffset: Int?
    var method: String = ""
    var path: String = "/"
    var contentLength: Int?
    var isChunkedTransfer: Bool = false

    func append(_ data: Data) {
        guard !data.isEmpty else { return }
        chunks.append(data)
        totalBytes += data.count
    }

    func joinedData() -> Data {
        if chunks.isEmpty { return Data() }
        if chunks.count == 1 { return chunks[0] }
        var combined = Data(capacity: totalBytes)
        for chunk in chunks {
            combined.append(chunk)
        }
        chunks = [combined]
        return combined
    }
}

final class LocalHTTPServer {
    private static let maxHeaderBytes = 64 * 1024
    private static let maxBodyBytes = 16 * 1024 * 1024

    private let dataStore: DataStore
    private let upstreamFetcher: UpstreamFetcher
    private let webRoot: URL
    private let pyodideRoot: URL
    private let pythonRoot: URL

    private let queue = DispatchQueue(label: "com.wodshi.pl5analyzer.httpserver", attributes: .concurrent)
    private let stateLock = NSLock()
    private var listener: NWListener?
    private var boundPort: UInt16 = 0

    var port: UInt16 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return boundPort
    }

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
        stateLock.lock()
        if listener != nil && boundPort > 0 {
            let existingPort = boundPort
            stateLock.unlock()
            return existingPort
        }
        stateLock.unlock()

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)

        let newListener = try NWListener(using: params)
        let readySem = DispatchSemaphore(value: 0)
        let initLock = NSLock()
        var initFinished = false
        var startError: Error?
        var resolvedPort: UInt16 = 0

        newListener.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                let assigned = newListener.port?.rawValue ?? 0
                initLock.lock()
                let shouldSignal = !initFinished
                if shouldSignal {
                    initFinished = true
                    resolvedPort = assigned
                }
                initLock.unlock()

                if let self {
                    self.stateLock.lock()
                    if self.listener === newListener {
                        self.boundPort = assigned
                    }
                    self.stateLock.unlock()
                }
                if shouldSignal {
                    readySem.signal()
                }

            case .failed(let err):
                initLock.lock()
                let shouldSignal = !initFinished
                if shouldSignal {
                    initFinished = true
                    startError = err
                }
                initLock.unlock()

                if let self {
                    self.stateLock.lock()
                    if self.listener === newListener {
                        self.listener = nil
                        self.boundPort = 0
                    }
                    self.stateLock.unlock()
                }
                if shouldSignal {
                    readySem.signal()
                }

            case .cancelled:
                initLock.lock()
                let shouldSignal = !initFinished
                if shouldSignal {
                    initFinished = true
                }
                initLock.unlock()

                if let self {
                    self.stateLock.lock()
                    if self.listener === newListener {
                        self.listener = nil
                        self.boundPort = 0
                    }
                    self.stateLock.unlock()
                }
                if shouldSignal {
                    readySem.signal()
                }

            default:
                break
            }
        }

        newListener.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }

        stateLock.lock()
        self.listener = newListener
        self.boundPort = 0
        stateLock.unlock()

        newListener.start(queue: queue)
        let waitResult = readySem.wait(timeout: .now() + 5.0)

        initLock.lock()
        let errCopy = startError
        let portCopy = resolvedPort
        initFinished = true
        initLock.unlock()

        if waitResult == .timedOut {
            stop()
            throw LocalServerError.failedToBind("等待端口就绪超时")
        }
        if let err = errCopy {
            stop()
            throw LocalServerError.failedToBind(err.localizedDescription)
        }
        guard portCopy > 0 else {
            stop()
            throw LocalServerError.failedToBind("未分配到有效本地端口")
        }

        stateLock.lock()
        self.boundPort = portCopy
        stateLock.unlock()
        return portCopy
    }

    func stop() {
        stateLock.lock()
        let active = listener
        listener = nil
        boundPort = 0
        stateLock.unlock()
        active?.cancel()
    }

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHTTPRequest(on: connection, buffer: ReceiveBuffer())
    }

    private func receiveHTTPRequest(on connection: NWConnection, buffer: ReceiveBuffer) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }
            if error != nil {
                connection.cancel()
                return
            }

            if let chunk = data, !chunk.isEmpty {
                buffer.append(chunk)
            }

            if buffer.headerEndOffset == nil {
                let snapshot = buffer.joinedData()
                if let headerEnd = snapshot.range(of: Data("\r\n\r\n".utf8)) {
                    let headerData = snapshot[..<headerEnd.lowerBound]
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

                    buffer.method = String(parts[0]).uppercased()
                    let rawTarget = String(parts[1])
                    buffer.path = rawTarget.split(separator: "?", maxSplits: 1).first.map(String.init) ?? "/"
                    buffer.headerEndOffset = headerEnd.upperBound

                    for line in lines.dropFirst() {
                        if let colon = line.firstIndex(of: ":") {
                            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                            let val = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                            if key == "content-length" {
                                guard let parsed = Int(val), parsed >= 0 else {
                                    self.sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain", body: Data("Invalid Content-Length".utf8))
                                    return
                                }
                                buffer.contentLength = parsed
                            } else if key == "transfer-encoding" && val.lowercased().contains("chunked") {
                                buffer.isChunkedTransfer = true
                            }
                        }
                    }

                    if buffer.isChunkedTransfer {
                        self.sendResponse(on: connection, status: 501, statusText: "Not Implemented", contentType: "text/plain", body: Data("Chunked Transfer-Encoding is not supported".utf8))
                        return
                    }

                    let expectsBody = buffer.method == "PUT" || buffer.method == "POST"
                    if expectsBody && buffer.contentLength == nil {
                        self.sendResponse(on: connection, status: 411, statusText: "Length Required", contentType: "text/plain", body: Data("Content-Length required".utf8))
                        return
                    }

                    let expectedLength = buffer.contentLength ?? 0
                    if expectedLength > Self.maxBodyBytes {
                        self.sendResponse(on: connection, status: 413, statusText: "Payload Too Large", contentType: "text/plain", body: Data("Payload exceeds limit".utf8))
                        return
                    }
                } else {
                    if isComplete || buffer.totalBytes > Self.maxHeaderBytes {
                        connection.cancel()
                        return
                    }
                    self.receiveHTTPRequest(on: connection, buffer: buffer)
                    return
                }
            }

            guard let bodyStart = buffer.headerEndOffset else {
                connection.cancel()
                return
            }

            let expectedLength = buffer.contentLength ?? 0
            let bodyReceived = buffer.totalBytes - bodyStart

            if bodyReceived > Self.maxBodyBytes {
                self.sendResponse(on: connection, status: 413, statusText: "Payload Too Large", contentType: "text/plain", body: Data("Payload exceeds limit".utf8))
                return
            }

            if bodyReceived < expectedLength {
                if isComplete {
                    // Client closed mid-body (e.g. terminated worker): NEVER write truncated payload!
                    self.sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain", body: Data("Truncated request body".utf8))
                    return
                }
                self.receiveHTTPRequest(on: connection, buffer: buffer)
                return
            }

            let full = buffer.joinedData()
            let bodyData: Data
            if expectedLength > 0 && bodyStart < full.count {
                let endIdx = min(full.count, bodyStart + expectedLength)
                bodyData = full.subdata(in: bodyStart..<endIdx)
            } else {
                bodyData = Data()
            }

            self.routeRequest(method: buffer.method, path: buffer.path, body: bodyData, connection: connection)
        }
    }

    private func routeRequest(method: String, path: String, body: Data, connection: NWConnection) {
        let decodedPath = path.removingPercentEncoding ?? path

        if method == "GET" && (decodedPath == "/" || decodedPath == "/index.html") {
            serveFile(at: webRoot.appendingPathComponent("index.html"), connection: connection)
            return
        }

        if method == "POST" && decodedPath == "/ios/data/batch" {
            guard !body.isEmpty,
                  let parsed = try? JSONSerialization.jsonObject(with: body) as? [String: String],
                  !parsed.isEmpty else {
                sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain; charset=utf-8", body: Data("Invalid batch payload".utf8))
                return
            }
            var dataMap: [String: Data] = [:]
            for (name, text) in parsed {
                dataMap[name] = Data(text.utf8)
            }
            do {
                try dataStore.writeFilesBatch(dataMap)
                sendResponse(on: connection, status: 200, statusText: "OK", contentType: "application/json", body: Data("{\"ok\":true}".utf8))
            } catch DataStoreError.forbiddenFilename {
                sendResponse(on: connection, status: 403, statusText: "Forbidden", contentType: "text/plain; charset=utf-8", body: Data("Forbidden".utf8))
            } catch DataStoreError.emptyPayload {
                sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain; charset=utf-8", body: Data("Empty file in batch".utf8))
            } catch {
                sendResponse(on: connection, status: 500, statusText: "Internal Server Error", contentType: "text/plain; charset=utf-8", body: Data(error.localizedDescription.utf8))
            }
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
                } catch DataStoreError.emptyPayload {
                    sendResponse(on: connection, status: 400, statusText: "Bad Request", contentType: "text/plain; charset=utf-8", body: Data("Empty payload rejected".utf8))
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
        let canonicalRoot = root.resolvingSymlinksInPath().standardizedFileURL.path
        let target = root.appendingPathComponent(relative).resolvingSymlinksInPath().standardizedFileURL
        guard target.path.hasPrefix(canonicalRoot + "/") else {
            sendResponse(on: connection, status: 403, statusText: "Forbidden", contentType: "text/plain", body: Data("Forbidden".utf8))
            return
        }
        serveFile(at: target, connection: connection)
    }

    private func serveFile(at fileURL: URL, connection: NWConnection) {
        guard FileManager.default.fileExists(atPath: fileURL.path),
              let data = try? Data(contentsOf: fileURL, options: .mappedIfSafe) else {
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
        let headerData = Data(header.utf8)

        if body.isEmpty {
            connection.send(content: headerData, completion: .contentProcessed { _ in
                connection.cancel()
            })
            return
        }

        // Send header and body separately to avoid duplicating large WASM/wheel payloads in RAM
        connection.send(content: headerData, isComplete: false, completion: .contentProcessed { error in
            if error != nil {
                connection.cancel()
                return
            }
            connection.send(content: body, isComplete: true, completion: .contentProcessed { _ in
                connection.cancel()
            })
        })
    }
}
