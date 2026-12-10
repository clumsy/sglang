import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.quantization import mxfp4
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models import ergo
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def _permute_indices(cache, x, epilogue_tile_m, num_elts_per_sf=None):
    return torch.arange(x.shape[0]).roll(3 if num_elts_per_sf else 1)


def _interleave(scales):
    return scales.flatten().roll(1)


class TestErgoMxfp4WeightUpdate(CustomTestCase):
    def setUp(self):
        for context in (
            get_context().override_server_args(model_path="dummy", device="cpu"),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_MXFP4,
                a2a_backend=MoeA2ABackend.NONE,
            ),
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            ),
            override_platform(is_sm100=True),
            patch.object(
                mxfp4,
                "get_w2_permute_indices_with_cache",
                _permute_indices,
                create=True,
            ),
            patch.object(
                mxfp4, "nvfp4_block_scale_interleave", _interleave, create=True
            ),
            patch.dict(
                mxfp4._flashinfer_mxfp4_permute_indices_device_cache, clear=True
            ),
            patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
            patch.object(
                flashinfer_trtllm,
                "reserve_trtllm_mxfp4_moe_workspace",
                lambda **kwargs: None,
            ),
        ):
            self.enterContext(context)

    def _build(self):
        config = ErgoConfig(
            hidden_size=256,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_intermediate_size=128,
        )
        return ergo.ErgoMoEFeedForward(
            config,
            layer_id=1,
            quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
            prefix="model.layers.1.mlp",
        )

    def _checkpoint(self, mlp, seed):
        gen = torch.Generator().manual_seed(seed)
        return {
            leaf: torch.randint(0, 256, param.shape, generator=gen, dtype=torch.uint8)
            for leaf, param in ergo._expert_stack_params(mlp).items()
        }

    def _load(self, mlp, slabs, first_expert_id=0):
        for leaf, slab in slabs.items():
            ergo._load_experts(
                mlp, leaf_name=leaf, experts=slab, first_expert_id=first_expert_id
            )
        DefaultModelLoader.postprocess_weights(mlp.experts, CPU)

    def test_update_writes_cold_start_layout_in_place(self):
        mlp = self._build()
        old = self._checkpoint(mlp, seed=0)
        new = self._checkpoint(mlp, seed=1)
        self._load(mlp, old)
        storage = {name: p.data_ptr() for name, p in mlp.experts.named_parameters()}

        DefaultModelLoader.restore_weights_before_loading(mlp.experts, CPU)
        update = {leaf: slab[1:3] for leaf, slab in new.items()}
        self._load(mlp, update, first_expert_id=1)

        reference = self._build()
        merged = {
            leaf: torch.cat([old[leaf][:1], new[leaf][1:3], old[leaf][3:]])
            for leaf in old
        }
        self._load(reference, merged)
        expected = dict(reference.experts.named_parameters())
        self.assertEqual(storage.keys(), expected.keys())
        for name, param in mlp.experts.named_parameters():
            self.assertEqual(param.data_ptr(), storage[name], name)
            self.assertTrue(
                torch.equal(
                    param.data.view(torch.uint8), expected[name].data.view(torch.uint8)
                ),
                name,
            )


if __name__ == "__main__":
    unittest.main()
