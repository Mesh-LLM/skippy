"""convert_hf_to_gguf.py with one fix: a Qwen4 target's set_vocab uses zero-arg super(), which breaks
when DFlashModel borrows it. Load the vocab from the target's tokenizer-compat/ with DFlash's own Qwen3 path."""
import runpy, sys, pathlib, json, os
SRC = pathlib.Path(os.environ["LLAMA_CONVERT_SRC"]).resolve()
sys.path.insert(0, str(SRC))
sys.argv[0] = str(SRC / "convert_hf_to_gguf.py")
from conversion import qwen as q
orig = q.DFlashModel.set_vocab
def set_vocab(self):
    cfg = json.loads((self.target_model_dir / "config.json").read_text())
    if not any(a.startswith("Qwen4") for a in cfg.get("architectures", [])):
        return orig(self)
    import shutil
    tok = pathlib.Path("qwen4-tok-job"); shutil.rmtree(tok, ignore_errors=True); shutil.copytree(self.target_model_dir / "tokenizer-compat", tok)
    tc = json.loads((tok / "tokenizer_config.json").read_text()); tc["tokenizer_class"] = "PreTrainedTokenizerFast"; tc.pop("auto_map", None)
    (tok / "tokenizer_config.json").write_text(json.dumps(tc))
    d = self.dir_model; self.dir_model = tok.resolve()
    try: q.Qwen3Model.set_vocab(self)
    finally: self.dir_model = d
    # DFlashModel.set_vocab writes the mask token after the vocab; keep that step
    mask_token_id = self.hparams.get("dflash_config", {}).get("mask_token_id")
    if mask_token_id is not None:
        self.gguf_writer.add_mask_token_id(mask_token_id)
q.DFlashModel.set_vocab = set_vocab
runpy.run_path(sys.argv[0], run_name="__main__")
