# 本机模型实测（2026-11-13）

## 配置与结论

- MacBook Pro，M1 Pro（8 核 CPU），16GB 统一内存，macOS 26.2。
- Ollama 0.40.16，Metal GPU；Qwen3 4B Q4_K_M。
- 模型 digest：359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7。
- 上下文 4096，输出上限 256，temperature=0，think=false，串行运行。
- API 报告模型驻留 3,181,631,242 字节（约 2.96GiB）；不是全系统内存峰值。
- 实际生成约 41–42 token/秒；首次请求约 7.93 秒，其中加载约 1.33 秒。

## 结果

| 用例 | 数量 | 结果 | 延迟中位数 |
| --- | --- | --- | --- |
| 初始自由文本资料问答 | 5 | 全部达到输出上限，不能视作完整任务成功 | 6.27秒 |
| JSON结构化三步计划 | 5 | 5/5符合schema | 0.90秒 |
| 原生检索工具选择 | 5 | 4/5工具名和参数通过检查；其中2例达到输出上限 | 4.40秒 |
| 调整后的JSON最终答案 | 5 | 5/5答案与来源字段正确，且非长度截断 | 0.54秒 |

初始脚本只检查数字与引用字符串，问答3/5通过这一弱检查，但人工查看发现5例都达到256-token上限，不能作为完成率。原始JSON保留check_passed字段以追溯，本报告作上述纠正。初始运行未保存done_reason，以eval_count达到上限及响应不完整判断风险；复测明确保存并检查done_reason。

这些是20个简单、相近的冒烟用例，不是独立的课程评测集，不能推断真实Agent成功率。原生工具测试只检查选择和参数，没有执行检索闭环。think=false下仍出现冗长输出；生产流程需约束最终输出并检测截断。

建议：本机以4B模型和4096上下文开始PR1/PR2，优先结构化计划与结果；保留参数校验、失败恢复和云端补充。8B尚未测试，不宣称其速度或稳定性。

## 文件与复现

- scripts/start_local_model.sh：启动本地服务（端口11435）。
- scripts/local_model_probe.py：第一轮15个用例。
- scripts/structured_qa_probe.py：改进输出约束后的5个用例。
- reports/local_probe.json / local_probe.log：第一轮记录。
- reports/structured_qa_probe.json：复测完整API响应。

在项目根目录执行：

```bash
./scripts/start_local_model.sh
# 另一个终端运行
python3 scripts/local_model_probe.py
python3 scripts/structured_qa_probe.py
```

运行文件位于.local-runtime并已忽略Git；Ollama启动时自动生成了用户目录下的默认身份密钥。没有调用付费模型API。官方权重与所有配置文件已按官方manifest校验SHA-256。

下载时Ollama内置下载器不兼容本机代理的DNS映射，使用curl从同一官方仓库取得文件并验证哈希后安装。不要在报告中把下载时间混入推理耗时。
