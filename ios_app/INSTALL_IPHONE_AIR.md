# 排列五分析（PL5 Analyzer）— iPhone Air 免费自签安装指南

安装包路径：`dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`  
适用机型：**iPhone Air**（及其他 iOS 17+ iPhone），100% 离线本地运行，无需连接电脑或自建服务器。

---

## 方法一：使用 Mac 上已安装的「爱思助手（i4Tools）」自签安装（最省事）

1. 用数据线将 **iPhone Air** 连接到这台 Mac，在手机上点「信任此电脑」并输入锁屏密码。
2. 打开 Mac 上的 **爱思助手（i4Tools）** → 顶部进入 **「工具箱」** → 点击 **「IPA 签名」**。
3. 在「使用 Apple ID 签名」中点击 **「添加 Apple ID」**，输入你自己的免费 Apple ID 账号与密码（仅用于向苹果申请 7 天个人开发证书）。
4. 点击 **「添加 IPA 文件」**，选中桌面的 `wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`。
5. 勾选你的 Apple ID 和该 IPA，点击 **「开始签名」**。
6. 签名完成后点击 **「打开已签名 IPA 位置」**，在爱思助手左侧 **「应用游戏」→「导入安装」** 中选择刚刚签名好的 `.ipa` 装入 iPhone Air。

---

## 首次打开前的 iPhone Air 两步设置（苹果系统要求）

1. **信任开发者证书**：
   打开 iPhone Air「设置」→「通用」→「VPN 与设备管理」→ 找到你的 Apple ID 证书 → 点「信任」。
2. **开启开发者模式**（若系统提示需要）：
   打开「设置」→「隐私与安全性」→ 滑到底部「开发者模式」→ 打开并按提示重启手机一次即可。

---

## 方法二：使用 Sideloadly 或 SideStore（可选）

- **Sideloadly**（Mac 免费工具）：把 `PL5-Analyzer-iPhoneAir-unsigned.ipa` 拖进窗口，填免费 Apple ID 点 Start 即可一键签名并直装到 iPhone Air。
- **SideStore**：首次配置后，每 7 天可以直接在 iPhone Air 上连 Wi-Fi 一键自动续签，不用再插电脑数据线。

---

## 使用与续签提示

- **离线运行**：App 内置了完整的 Python + NumPy / SciPy / Scikit-Learn / Pandas 离线引擎和历史数据。首次打开后 2~4 秒先展示看板，顶部状态从「引擎预热中...」变为「离线就绪」后，即可随时运行 ML 预测、近期规律雷达与全栈融合。
- **刷新数据**：联网点击「刷新数据」会直接从 `kaijiang.500.com` 拉取最新开奖并同步更新本地近 90 期与全量缓存；断网时自动回退本地历史。
- **7 天续签不丢数据**：免费 Apple ID 自签证书有效期为 7 天。到期后**用同一个 Apple ID 重新覆盖签名安装即可，不要先卸载 App**，本地已经刷新的历史数据会完整保留。
