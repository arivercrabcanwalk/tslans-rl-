# 论文正文与复现材料

**Joint Station Siting and Sortie Planning for Power-Line Inspection under Time-Varying Winds**

这里归档的是 2026 年 12 月 7 日整理的 ICAPS 2027 匿名稿。

| 文件 | 内容 |
| --- | --- |
| [正文 PDF](ICAPS_2027_Final_Main_Paper.pdf) | PALNS 与 JALNS 的问题建模、方法和主要实验 |
| [LaTeX 源码](ICAPS_2027_Final_Manuscript_Source.zip) | 主文、参考文献、排版文件与主文所用的矢量图 |
| [图件包](ICAPS_2027_Final_Figure_Assets.zip) | 终稿五张图的 PDF、SVG、PNG、绘图脚本与图件核验记录 |
| [投稿摘要](ICAPS_2027_Final_EasyChair_Abstract.txt) | 单独存档的 EasyChair 文本 |
| [匿名附录](ICAPS_2027_Anonymous_Appendix.pdf) | 实验协议、扩展结果、静风整数下界与核验说明 |
| [匿名复现包](ICAPS_2027_Visual_Anonymous_Supplement.zip) | 存档算例、路线结果、证书及复算程序。包沿用 Visual 文件名，其内的 Supplement.pdf 与上列匿名附录一致 |

研究从 Liu 等人的 120 个静风算例出发，将异构站点选址和多航次路径规划扩展到时变风场。最终方法用 JALNS 交错搜索站点与航次调整，再用 PALNS 的学习策略选择搜索动作。实验依次核对有风两阶段基线、同引擎控制器、留出地图、匹配电量裕度的风场对照、压力回放和屏东历史气象回放。静风下界针对论文规定的实际起飞站覆盖约束，历史工作簿的逐例差异见附录。

正文源码解压后，在含 `main.tex` 的目录运行 `latexmk -pdf main.tex`。复现包的入口和运行要求见压缩包内的 `README.md`。可在本目录运行 `shasum -a 256 -c SHA256SUMS.txt` 校验文件。
