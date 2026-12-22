import json
import threading
import zipfile
from pathlib import Path

from retrieval import Retriever


def passages(path):
    with zipfile.ZipFile(path) as archive:
        for name in ("train.json", "dev.json"):
            with archive.open(name) as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        if all(row[key].strip() for key in ("question", "context", "answer")):
                            yield row["context"].strip()


class Reader:
    def __init__(self, directory):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()

    def __call__(self, question, context):
        with self.lock, self.torch.inference_mode():
            tokens = self.tokenizer(
                f"question:{question} context:{context}",
                return_tensors="pt", truncation=True, max_length=512
            ).to(self.device)
            ids = self.model.generate(
                input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
                num_beams=4, max_new_tokens=64
            )
            return self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()


class QA:
    def __init__(self, contexts, reader=None):
        self.index = Retriever()
        self.index.build(contexts)
        self.reader = reader

    @classmethod
    def load(cls, directory=None):
        return cls(passages(Path(__file__).with_name("data.zip")),
                   Reader(directory) if directory else None)

    def status(self):
        return {"passages": len(self.index.contexts), "model": bool(self.reader)}

    def ask(self, question, top_k=3):
        matches = self.index.retrieve(question, top_k, return_scores=True)
        answer = source = None
        if self.reader:
            for rank, match in enumerate(matches, 1):
                candidate = self.reader(question, match["context"]).strip()
                if candidate and candidate in match["context"]:
                    answer, source = candidate, rank
                    break
        return {"question": question, "answer": answer, "source": source,
                "matches": matches, "model": bool(self.reader)}
