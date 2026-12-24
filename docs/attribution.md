# Attribution and scope

The scheduler and paired evaluation protocols accompany *Causality Lives Between Steps: What Autoregressive Video Diffusion Needs from Its Past* by Zekun Zhang, Yixiang Cai, Zhenyi Deng, Tianle Liu, Tianxiang Wang, Zhengyang Huang, Yuxi Liu and Kun Yuan.

The base boundary-to-interior transition ratio follows Adrien Ramanana Rahary, Yutong Bai, Nicolas Dufour, Patrick Pérez and David Picard, [Rethinking Video Autoencoders for Interactive World Models](https://arxiv.org/abs/2610.30129). This implementation measures latent and band-specific excess over a paired standard decode and offers a separate local pixel protocol.

The adapters call externally installed model code. They do not include the upstream checkouts, pretrained weights or input datasets. Please acknowledge the models used in your results and follow each project's code and checkpoint terms.

- [SolarWM](https://github.com/Junchao-cs/SolarWM) and its [H3 checkpoint](https://huggingface.co/junchaoh-cs/SolarWM-H3-33B)
- [minWM](https://github.com/shengshu-ai/minWM) and its [checkpoint collection](https://huggingface.co/MIN-Lab/minWM)

The StepRelay code and seam metrics are licensed under [Apache-2.0](../LICENSE). This license covers the code in this repository. Check the upstream licenses separately before using or distributing any model or data.
