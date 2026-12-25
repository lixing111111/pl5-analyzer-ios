import UIKit
import WebKit

private final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
    weak var delegate: WKScriptMessageHandler?

    init(delegate: WKScriptMessageHandler) {
        self.delegate = delegate
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        delegate?.userContentController(userContentController, didReceive: message)
    }
}

final class DashboardViewController: UIViewController, WKNavigationDelegate, WKScriptMessageHandler {
    private static let bgPrimary = UIColor(red: 7.0 / 255.0, green: 13.0 / 255.0, blue: 26.0 / 255.0, alpha: 1.0)
    private static let bgCard = UIColor(red: 15.0 / 255.0, green: 26.0 / 255.0, blue: 46.0 / 255.0, alpha: 0.96)
    private static let cardBorder = UIColor(red: 30.0 / 255.0, green: 46.0 / 255.0, blue: 74.0 / 255.0, alpha: 1.0)
    private static let accentCyan = UIColor(red: 34.0 / 255.0, green: 211.0 / 255.0, blue: 238.0 / 255.0, alpha: 1.0)
    private static let textPrimary = UIColor(red: 230.0 / 255.0, green: 237.0 / 255.0, blue: 247.0 / 255.0, alpha: 1.0)
    private static let textSecondary = UIColor(red: 148.0 / 255.0, green: 163.0 / 255.0, blue: 184.0 / 255.0, alpha: 1.0)
    private static let errorRed = UIColor(red: 248.0 / 255.0, green: 113.0 / 255.0, blue: 113.0 / 255.0, alpha: 1.0)

    private var webView: WKWebView!
    private var localServer: LocalHTTPServer?
    private var serverPort: UInt16 = 0
    private var dashboardReady = false

    private let splashOverlay = UIView()
    private let splashCard = UIView()
    private let titleLabel = UILabel()
    private let statusLabel = UILabel()
    private let spinner = UIActivityIndicatorView(style: .medium)
    private let errorLabel = UILabel()
    private let retryButton = UIButton(type: .system)

    private let lightImpact = UIImpactFeedbackGenerator(style: .light)
    private let mediumImpact = UIImpactFeedbackGenerator(style: .medium)

    override var preferredStatusBarStyle: UIStatusBarStyle {
        .lightContent
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = Self.bgPrimary
        setupWebView()
        setupSplashOverlay()
        lightImpact.prepare()
        startEngineAndLoad()
    }

    deinit {
        webView?.configuration.userContentController.removeScriptMessageHandler(forName: "iosBridge")
        localServer?.stop()
    }

    private func setupWebView() {
        let controller = WKUserContentController()
        controller.add(WeakScriptMessageHandler(delegate: self), name: "iosBridge")

        let config = WKWebViewConfiguration()
        config.userContentController = controller
        config.allowsInlineMediaPlayback = true
        config.websiteDataStore = .nonPersistent()

        webView = WKWebView(frame: .zero, configuration: config)
        webView.translatesAutoresizingMaskIntoConstraints = false
        webView.navigationDelegate = self
        webView.isOpaque = false
        webView.backgroundColor = Self.bgPrimary
        webView.scrollView.backgroundColor = Self.bgPrimary
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.scrollView.showsHorizontalScrollIndicator = false
        webView.scrollView.bounces = true
        webView.allowsBackForwardNavigationGestures = false

        view.addSubview(webView)
        NSLayoutConstraint.activate([
            webView.topAnchor.constraint(equalTo: view.topAnchor),
            webView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            webView.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
    }

    private func setupSplashOverlay() {
        splashOverlay.translatesAutoresizingMaskIntoConstraints = false
        splashOverlay.backgroundColor = Self.bgPrimary

        splashCard.translatesAutoresizingMaskIntoConstraints = false
        splashCard.backgroundColor = Self.bgCard
        splashCard.layer.cornerRadius = 18
        splashCard.layer.borderWidth = 1
        splashCard.layer.borderColor = Self.cardBorder.cgColor

        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.text = "排列五 · 前四位分析助手"
        titleLabel.font = .systemFont(ofSize: 20, weight: .bold)
        titleLabel.textColor = Self.textPrimary
        titleLabel.textAlignment = .center

        spinner.translatesAutoresizingMaskIntoConstraints = false
        spinner.color = Self.accentCyan
        spinner.startAnimating()

        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        statusLabel.text = "正在准备离线分析环境..."
        statusLabel.font = .systemFont(ofSize: 14, weight: .medium)
        statusLabel.textColor = Self.textSecondary
        statusLabel.textAlignment = .center
        statusLabel.numberOfLines = 0

        errorLabel.translatesAutoresizingMaskIntoConstraints = false
        errorLabel.font = .systemFont(ofSize: 13)
        errorLabel.textColor = Self.errorRed
        errorLabel.textAlignment = .center
        errorLabel.numberOfLines = 0
        errorLabel.isHidden = true

        retryButton.translatesAutoresizingMaskIntoConstraints = false
        retryButton.setTitle("重试启动", for: .normal)
        retryButton.setTitleColor(Self.bgPrimary, for: .normal)
        retryButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .semibold)
        retryButton.backgroundColor = Self.accentCyan
        retryButton.layer.cornerRadius = 12
        retryButton.isHidden = true
        retryButton.addTarget(self, action: #selector(handleRetryTapped), for: .touchUpInside)

        let stack = UIStackView(arrangedSubviews: [titleLabel, spinner, statusLabel, errorLabel, retryButton])
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.axis = .vertical
        stack.spacing = 14
        stack.alignment = .center

        splashCard.addSubview(stack)
        splashOverlay.addSubview(splashCard)
        view.addSubview(splashOverlay)

        NSLayoutConstraint.activate([
            splashOverlay.topAnchor.constraint(equalTo: view.topAnchor),
            splashOverlay.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            splashOverlay.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            splashOverlay.bottomAnchor.constraint(equalTo: view.bottomAnchor),

            splashCard.centerXAnchor.constraint(equalTo: splashOverlay.centerXAnchor),
            splashCard.centerYAnchor.constraint(equalTo: splashOverlay.centerYAnchor),
            splashCard.leadingAnchor.constraint(greaterThanOrEqualTo: splashOverlay.leadingAnchor, constant: 24),
            splashCard.trailingAnchor.constraint(lessThanOrEqualTo: splashOverlay.trailingAnchor, constant: -24),
            splashCard.widthAnchor.constraint(lessThanOrEqualToConstant: 360),

            stack.topAnchor.constraint(equalTo: splashCard.topAnchor, constant: 28),
            stack.bottomAnchor.constraint(equalTo: splashCard.bottomAnchor, constant: -28),
            stack.leadingAnchor.constraint(equalTo: splashCard.leadingAnchor, constant: 24),
            stack.trailingAnchor.constraint(equalTo: splashCard.trailingAnchor, constant: -24),

            retryButton.widthAnchor.constraint(equalToConstant: 160),
            retryButton.heightAnchor.constraint(equalToConstant: 44),
        ])
    }

    @objc private func handleRetryTapped() {
        mediumImpact.impactOccurred()
        startEngineAndLoad()
    }

    private func showLoading(message: String) {
        splashOverlay.layer.removeAllAnimations()
        splashOverlay.alpha = 1.0
        splashOverlay.isHidden = false
        statusLabel.text = message
        spinner.isHidden = false
        spinner.startAnimating()
        errorLabel.isHidden = true
        retryButton.isHidden = true
    }

    private func showError(detail: String) {
        splashOverlay.layer.removeAllAnimations()
        splashOverlay.alpha = 1.0
        splashOverlay.isHidden = false
        statusLabel.text = "启动离线分析引擎失败"
        spinner.stopAnimating()
        spinner.isHidden = true
        errorLabel.text = detail
        errorLabel.isHidden = false
        retryButton.isHidden = false
    }

    private func fadeOutSplash() {
        guard !splashOverlay.isHidden else { return }
        UIView.animate(withDuration: 0.26, animations: {
            self.splashOverlay.alpha = 0.0
        }, completion: { _ in
            self.splashOverlay.isHidden = true
        })
    }

    private func startEngineAndLoad() {
        dashboardReady = false
        showLoading(message: "正在初始化本地数据目录...")

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                let dataStore = try DataStore()
                _ = try dataStore.seedIfNeeded()

                DispatchQueue.main.async {
                    self.statusLabel.text = "正在启动本地资源服务..."
                }

                let server: LocalHTTPServer
                if let existing = self.localServer {
                    server = existing
                } else {
                    server = try LocalHTTPServer(dataStore: dataStore)
                    self.localServer = server
                }
                let boundPort = try server.start()
                self.serverPort = boundPort

                DispatchQueue.main.async {
                    self.statusLabel.text = "正在加载离线 Python 分析引擎..."
                    guard let url = URL(string: "http://127.0.0.1:\(boundPort)/") else {
                        self.showError(detail: "无效的本地服务地址")
                        return
                    }
                    self.webView.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData))
                }
            } catch {
                DispatchQueue.main.async {
                    self.showError(detail: error.localizedDescription)
                }
            }
        }
    }

    // MARK: - WKScriptMessageHandler

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "iosBridge", let body = message.body as? [String: Any] else {
            return
        }
        let type = body["type"] as? String ?? ""
        switch type {
        case "stage":
            if !dashboardReady, let text = body["message"] as? String, !text.isEmpty {
                statusLabel.text = text
            }
        case "ready":
            dashboardReady = true
            fadeOutSplash()
        case "error":
            let detail = (body["detail"] as? String) ?? "未知引擎错误"
            showError(detail: detail)
        case "haptic":
            let style = (body["style"] as? String) ?? "light"
            if style == "medium" {
                mediumImpact.impactOccurred()
            } else {
                lightImpact.impactOccurred()
            }
        default:
            break
        }
    }

    // MARK: - WKNavigationDelegate

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.allow)
            return
        }
        let host = url.host?.lowercased() ?? ""
        if host == "127.0.0.1" || host == "localhost" || url.scheme == "about" {
            decisionHandler(.allow)
            return
        }
        if url.scheme == "http" || url.scheme == "https" {
            UIApplication.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.cancel)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        showError(detail: "页面加载失败：\(error.localizedDescription)")
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        showError(detail: "页面渲染失败：\(error.localizedDescription)")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        dashboardReady = false
        showError(detail: "系统内存回收导致离线分析引擎重置，请点击「重试启动」恢复看板。")
    }
}
