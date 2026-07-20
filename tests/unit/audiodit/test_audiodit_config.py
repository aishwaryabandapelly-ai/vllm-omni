# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for AudioDiT config registration."""

import pytest
from transformers import AutoConfig
from transformers.models.umt5.configuration_umt5 import UMT5Config

from vllm_omni.transformers_utils.configs import AudioDiTConfig, AudioDiTVaeConfig


@pytest.mark.cpu
class TestAudioDiTConfig:
    def test_defaults_match_reference_config(self):
        config = AudioDiTConfig()

        assert config.model_type == "audiodit"
        assert config.dit_dim == 1536
        assert config.dit_depth == 24
        assert config.dit_heads == 24
        assert config.latent_dim == 64
        assert config.sampling_rate == 24000
        assert config.latent_hop == 2048
        assert config.max_wav_duration == 30.0
        assert config.text_encoder_model == "google/umt5-base"

        assert config.hidden_size == config.dit_dim
        assert config.num_hidden_layers == config.dit_depth
        assert config.num_attention_heads == config.dit_heads

        assert isinstance(config.vae_config, AudioDiTVaeConfig)
        assert config.vae_config.model_type == "audiodit_vae"
        assert config.vae_config.sample_rate == 24000
        assert config.vae_config.downsampling_ratio == 2048

    def test_nested_config_dicts_are_converted(self):
        config = AudioDiTConfig(
            vae_config={
                "sample_rate": 16000,
                "latent_dim": 32,
            },
            text_encoder_config={
                "d_model": 512,
            },
        )

        assert isinstance(config.vae_config, AudioDiTVaeConfig)
        assert config.vae_config.sample_rate == 16000
        assert config.vae_config.latent_dim == 32

        assert isinstance(config.text_encoder_config, UMT5Config)
        assert config.text_encoder_config.d_model == 512
        assert config.get_text_config() is config.text_encoder_config

    def test_autoconfig_registration(self):
        audiodit_config = AutoConfig.for_model("audiodit")
        audiodit_vae_config = AutoConfig.for_model("audiodit_vae")

        assert isinstance(audiodit_config, AudioDiTConfig)
        assert isinstance(audiodit_vae_config, AudioDiTVaeConfig)
