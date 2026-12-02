# GROUPED-01 · 已验证的本地源码与测试

来源：[AMD-AGI/Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo)，[原版 pin](https://github.com/AMD-AGI/Primus-Turbo/commit/de8fa6ca7f4986334070d5ee62beee07552f8ad8)。源码保留原版权标头，随附[上游 MIT 声明](LICENSE)（[上游完整 LICENSE](https://github.com/AMD-AGI/Primus-Turbo/blob/de8fa6ca7f4986334070d5ee62beee07552f8ad8/LICENSE)）。两个本地提交不是上游发布或公开提交链接。

|顺序|本地提交|Primus-Turbo 中的路径|
|---|---|---|
|1 · 只加测试，kernel 仍是原版|`eb96c39d70319c94b7b9b396b06d2daab3303a7c`|`tests/pytorch/ops/test_grouped_gemm_hipblaslt.py`|
|2 · 只修 kernel，测试字节不变|`8b3b08001cc58ff613f1d2aacdc76a23cd39a86d`|`csrc/kernels/grouped_gemm/hipblaslt_grouped_gemm.cu`|

|Git 对象|原/修复文件 SHA-256|
|---|---|
|原版及只加测试时的 TU，`644d8f47dabf251d0378fe66733835fc08ed8948`|`d70021d1fc3cc5f9da2fa7583cb33bc2f16a921bdb2b64bbd9369022ee8910fa`|
|[修复后的 TU](hipblaslt_grouped_gemm.cu)，`e5b270a1bb921796471f49189361e1ded21bc7ae`|`3662da7367fcb94f8b5ec25aba7aeb801cea5c1d68eb373f16290f0167c14cd2`|
|[原样回归测试](test_grouped_gemm_hipblaslt.py)，`3e3e49d7bba6cf67390841e8b1f776c4f22b2f9d`|`946473792a6b4606df8ca5f924bb7e4d919cd8cef4065b6a71ddb2d9857dfda9`|

在本目录可只读核验文件：

```sh
sha256sum -c <<'EOF'
3662da7367fcb94f8b5ec25aba7aeb801cea5c1d68eb373f16290f0167c14cd2  hipblaslt_grouped_gemm.cu
946473792a6b4606df8ca5f924bb7e4d919cd8cef4065b6a71ddb2d9857dfda9  test_grouped_gemm_hipblaslt.py
EOF
```

复现源码变更无需旧运行目录：从原版 pin 取两个独立源码快照。两边都把归档测试置于上表路径，产生旧源码+测试；只在新快照把归档 `.cu` 覆盖至上表的 TU 路径，产生新源码+同测试。原/新 TU 的 SHA-256 可按表复核。若持有本地对象，也可按上表顺序导出 `git diff --full-index <parent> <commit>` 并应用；不需要带作者邮件的补丁。归档不含可执行制品。

历史同依赖、同编译设置的配对 TU 动态核验只覆盖两组 BF16 NT 前向：公开回归 `test_grouped_gemm_hipblaslt.py::test_empty_expert_preserves_weight_index`（旧数值失败、新通过），以及生产形状的合成 base/probe（全图 **3,842/3,848/6→0/0/0**）。历史另行链接的开发 DSO 只跑了小回归，未匹配严格的历史导出签名；这不是 wheel、FP16、FP8、NN、反向或发布版本的验证。任何重新执行都需单独授权；本归档未启动 GPU。
