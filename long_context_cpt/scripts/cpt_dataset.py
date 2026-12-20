#!/usr/bin/env python3
"""Custom SFT dataset for long-context CPT parquet shards.

The builder stores chat messages as JSON strings (messages_json / tools_json)
to keep a stable parquet schema even when only some trajectories carry tool
calls.  This subclass rebuilds the 'messages' and 'tools' columns and then
reuses MultiTurnSFTDataset's tokenization and loss masking:

  * full_text documents are emitted as a single assistant message, so all
    document content tokens contribute to the loss;
  * instruction CoT / agentic rows only compute loss on assistant tokens;
    system, user and tool observation tokens are masked by the parent class.

Wire it through:
  data.custom_cls.path=<repo>/long_context_cpt/scripts/cpt_dataset.py
  data.custom_cls.name=CPTMultiTurnSFTDataset
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.utils.tokenizer.chat_template import extract_system_prompt_and_generation


class CPTMultiTurnSFTDataset(MultiTurnSFTDataset):
    def _read_files_and_process(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            dataframe = pd.read_parquet(parquet_file)
            if self.messages_key not in dataframe.columns:
                if "messages_json" not in dataframe.columns:
                    raise ValueError(f"{parquet_file} has neither {self.messages_key!r} nor 'messages_json'")
                dataframe[self.messages_key] = dataframe["messages_json"].map(
                    lambda value: json.loads(value) if isinstance(value, str) else value
                )
            if self.tools_key not in dataframe.columns and "tools_json" in dataframe.columns:
                dataframe[self.tools_key] = dataframe["tools_json"].map(
                    lambda value: json.loads(value)
                    if isinstance(value, str) and value.strip() and value.strip() != "null"
                    else None
                )
            dataframes.append(dataframe)

        self.dataframe = pd.concat(dataframes, ignore_index=True)
        total = len(self.dataframe)
        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                rng_args = (self.seed,) if self.seed is not None else ()
                rng = np.random.default_rng(*rng_args)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.iloc[indices.tolist()].reset_index(drop=True)

        self.messages = self.dataframe[self.messages_key].tolist()
        if self.tools_key in self.dataframe.columns:
            self.tools = self.dataframe[self.tools_key].tolist()
        else:
            self.tools = None
        self.enable_thinking = None
        self.system_prompt, self.generation_prompt = extract_system_prompt_and_generation(
            self.tokenizer, **self.apply_chat_template_kwargs
        )
