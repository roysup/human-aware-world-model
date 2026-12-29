# DreamerV3 golden references used by the DV3 port's tests

Byte copies of the eager-mode golden set of the reference harness (not included), generated from the official DreamerV3 code at commit `e3f02248693a79dc8b0ebd62c93683888ddaccfe` in float32 on CPU. `MANIFEST.json` is the harness's manifest of the whole set; `rssm/dv3/tests/goldens.py` checks each file used here against its SHA-256 before use. Only the cases that the tests use are copied.

| File | Used by | SHA-256 |
|---|---|---|
| `MANIFEST.json` | RSSM tests | `27b475ac897b4b43c80c1e2b5d4a18302065257e13cac464de6fc8efe45810fe` |
| `dictconcat.npz` | RSSM tests | `83a531a18c305f8b62594198a8a5c0dc2c0be56b818414fe5eebf0143c6777a1` |
| `init_stats_12m.json` | RSSM tests, head / observation tests (`rew/`, `pol/`) | `9562b59ce9290ba2be38f94dff006e0543f960e46329d0e88903d697e4b9345c` |
| `outs.npz` | RSSM tests (OneHot, Categorical), head / observation tests (TwoHot, symlog, symexp) | `5539a720f794acb1a8e4d49d030077305764668105b0af0ba0c5d39b5af0e18f` |
| `rssm_core.npz` | RSSM tests | `aac45fee2cbea01b8ea7b54cdf2d62849ab6f69e72f58ade01ceb31ee698c83f` |
| `rssm_imagine.npz` | RSSM tests, actor-critic tests (T-IM-1) | `f933687706ed668f71be0c9f8336801f5b55542d526e1c4d43adcb856293ca52` |
| `rssm_imagine_policy.npz` | RSSM tests, actor-critic tests (T-IM-1) | `0c633268f3dd0c64c32a9d9d6a36aef5a01c179e69d77ea7ee72535ea8d85af0` |
| `rssm_loss_dyn_only.npz` | RSSM tests | `13dedcd1ac208e8371ac55471c4c14170f4a0322e23ff84c7dcbfe7a96db5cd9` |
| `rssm_loss_fn0.npz` | RSSM tests | `bcb7ed6e41b2c4833fee304ccf02b65a84817f1311de9c65cefb98b5ab435ec8` |
| `rssm_loss_fn1.npz` | RSSM tests | `8741bdde1180139d82182e83969d6eaa0847ac5491a03f5846af6172ad1071be` |
| `rssm_loss_rep_only.npz` | RSSM tests | `281069b6552809762f5e84b56bd72528550d3cfd97a983c2698567e6cb3817fe` |
| `rssm_observe.npz` | RSSM tests | `9401747df923ef2d65cd8ec1d6b8b036388743db0520de6cd150b36d028c3326` |
| `rssm_prior.npz` | RSSM tests | `36f5e95c7cd7009d0cf4c41c081e13ffd2bdae127dfeaf549634f444f73da286` |
| `head_reward_os0.npz` | head / observation tests | `974e64ba6c6b9bbc23cff89a76db8a7a54c47a8150e6c5bab60cb245e0444ac7` |
| `head_reward_os1.npz` | head / observation tests | `fda8d82e08bdcaed8f3c2e29ed1f4e47754070a1d2d53d739796d5c81ffafc7c` |
| `head_reward_nd.npz` | head / observation tests, actor-critic tests (T-IM-1 reward composition) | `3b1f9c1d28242633c8aa3521848d30fbb6c720aed372057f81c0faeb9e97b58b` |
| `head_continue.npz` | head / observation tests | `34cd358378470b5886f599c6f072d36a489d3e3bc1dd1a1fa9ae90c0f5ed0334` |
| `head_policy.npz` | head / observation tests | `0b7641dc5dadd25b56e2da16edf513ae0bb229eb109f2c05cb5dfd7f578928c7` |
| `head_policy_os1.npz` | head / observation tests | `661009c634441bfbf0c86d4237bb39cfc4718721769ee5128129484341eeba23` |
| `slowmodel.npz` | head / observation tests | `e1c3fc9d7d8b8f483d0c76870f264335863c10fb29b2ce90bcb6c5b24793969d` |
| `lambda_return.npz` | actor-critic tests | `82bcaafc6c0d41634610199724d4db5a859db3d6898019d26e04b16e814c3152` |
| `imag_loss.npz` | actor-critic tests | `e015d8651f72f61e41922d5032f0813e3f9f173fa0ff0808fdead01b45f531fc` |
| `imag_loss_os0.npz` | actor-critic tests | `7b1e5e193894082309ca3f09d01c7e3c64a0352cbff1095d6118a702f1183f6a` |
| `imag_loss_nd.npz` | actor-critic tests | `e53b8b067ea932d77b0cdff9a18cc73e3e988ed6d1d182bc9ac4db6ca4ffa680` |
| `repl_loss.npz` | actor-critic tests | `cd93b65653c49518fb6569f79cb215fd757cb9c12f37f16e4794a53dd92939b2` |
| `repl_loss_os0.npz` | actor-critic tests | `53dac15563b5e34cb9e48d988d47ef6ecb6c3155977826067442800c964a7b7a` |
| `repl_loss_nd.npz` | actor-critic tests | `0eeefaa57571f748fd29cdc59d44c12623bb5fd66480beca5083303546c7175e` |
| `normalize_perc.npz` | actor-critic tests | `4ed2f00210d890d9b5765d044e947d32ecd4cc830d2f155ed679356e7cb74e33` |
| `normalize_perc_debias.npz` | actor-critic tests | `b9a703c3f5d8c727885e5c6b4b44136870396416c6ae78de4e6df4d9dc177437` |
| `optimizer.npz` | trainer tests (T-OPT-1, T-OPT-2 probe steps) | `d644eeb27c118aa3b87774a2b7a17b0293ac9fe70ea099c0f9707f3b1029602e` |
| `optimizer_long.npz` | trainer tests (T-OPT-1 1,100 steps, T-OPT-2 schedule) | `94e0e98d577ddcac27f88beb10acd654e1969e4b12b63e5a1771ee240bfbb4d6` |
| `ratio_digest.json` | trainer tests (T-SCH-1); derived, see below | `250a12a29f5a1235dcac9174e70a14875e156018436345620a2c07f58455faa0` |

Decisive comparisons use this eager set. The harness's compiled (jit) set is information only and is not copied.

The outscale-1 variants `imag_loss` and `repl_loss` are the harness's numerical-range stress cases (values up to ~1e6; `np_reference.py`). Their forward values are compared with the golden tolerance; their gradients are compared with a float64 evaluation of the same computation (a deviation in the test procedure, documented in `test_ac_v3.py`). These cases amplify the last-bit differences between the port's float32 TwoHot bins and DreamerV3's (at most 2e-6 relative; they depend on the torch version) about 100-fold, enough to move a gradient past the 1e-4 tolerance on some torch versions; the golden itself is within 2.5e-5 of a float64 evaluation with DreamerV3's bins. The decisive golden comparisons of the critic path are the `_os0` and `_nd` cases.

`../data/replay_obs_values.json` is not a DreamerV3 golden: it is the per-channel census of the observation values stored in 11 recorded training-replay snapshots (2.2M observations; provenance with the SHA-256 of every snapshot inside the file), the input of T-OBS-1 / T-REC-4.

`ratio_digest.json` is not a byte copy: it holds, for each of the six configurations of the eager set's `ratio.npz` (sha256 `79f8820832ad8ed313eae079ea3615ea04c61530ff4d89442da7950a81a33035`, checked against `MANIFEST.json` when it was derived and recorded in the file), the SHA-256 of the raw bytes of the recorded `update_steps` (int64) and `repeats` (int32), their length, sum and first / last step. Comparing these digests is an exact comparison of the arrays; the 5.3 MB file itself is not copied. Derived by a separate script (`derive_ratio_digest.py`, not included).
