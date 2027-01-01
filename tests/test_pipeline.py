"""Offline API collection and end-to-end pipeline on invented article text."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src import collect_guardian

class PipelineTests(unittest.TestCase):
    def test_synthetic_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=root/"raw.jsonl";dataset=root/"dataset.csv";out=root/"results"
            items=[]
            for i in range(60):
                aid=i%2==0
                text=("mutual aid community kitchen neighbours solidarity meals" if aid else
                      "food poverty food bank hunger benefits household")
                text+=" "+["happy helpful","awful crisis","support hopeful"][i%3]
                items.append({"id":f"article-{i}","webTitle":f"Synthetic example {i}",
                              "webPublicationDate":f"202{(i//2)%4}-01-01T00:00:00Z",
                              "fields":{"bodyText":text}})
            raw.write_text("\n".join(map(json.dumps,items))+"\n")
            def run(module,*args):
                subprocess.run([sys.executable,"-m",f"src.{module}",*map(str,args)],check=True,capture_output=True,text=True)
            run("build_dataset","--raw",raw,"--out_csv",dataset)
            run("train_models","--data",dataset,"--out_dir",out,"--n_topics",3)
            run("cosine_similarity","--data",dataset,"--out_dir",out)
            run("word_cooccurrence","--data",dataset,"--out_dir",out,"--min_df",2,"--max_df",.95)
            run("sentiment_analysis","--data",dataset,"--out_dir",out)
            for name in ("topics.txt","topic_trends.png","framing_metrics.txt","nearest_neighbors.csv",
                         "top30_word_pairs.csv","sentiment_scored.csv","sentiment_by_year.csv","sentiment_by_bucket.csv"):
                self.assertTrue((out/name).stat().st_size>0,name)

    def test_mocked_collector_resume(self):
        class Response:
            status_code=200
            ok=True
            def __init__(self,page):
                self.page=page
            def json(self):
                return {"response":{"status":"ok","pages":2,"results":[{"id":f"article-{self.page}"}]}}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"raw.jsonl"
            args=["collect_guardian","--out",str(out),"--from_date","2020-01-01","--to_date","2020-12-31",
                  "--polite_sleep","0","--max_requests","1"]
            with patch.dict(os.environ,{"GUARDIAN_API_KEY":"test-only"}), patch("sys.argv",args), patch(
                "src.collect_guardian.requests.Session") as session:
                get=session.return_value.__enter__.return_value.get
                get.side_effect=lambda url,params,timeout:Response(params["page"])
                collect_guardian.main()
                for _ in range(4):
                    collect_guardian.main()
                self.assertEqual(get.call_count,4)
            self.assertEqual(len(out.read_text().splitlines()),2)

if __name__=="__main__":
    unittest.main()
