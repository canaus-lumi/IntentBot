"""Plot only measurements present in the benchmark output."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plots(directory):
    results=json.loads((directory/"evaluation_results.json").read_text())
    figures=directory/"figures"
    figures.mkdir(exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    def bars(frame, columns, title, filename, scale=1, ylabel="Percent"):
        available=[k for k in columns if k in frame and frame[k].notna().any()]
        if not available:
            return
        axis=(frame[available]*scale).plot.bar(rot=0,figsize=(9,4),title=title)
        axis.set_ylabel(ylabel)
        axis.figure.tight_layout()
        axis.figure.savefig(figures/filename,dpi=300)
        plt.close(axis.figure)

    clf=pd.DataFrame(results.get("classification",{})).T
    chat=pd.DataFrame(results.get("chatbot",{})).T
    bars(clf,["closed_set_accuracy","correct_acceptance","macro_f1"],
         "Intent classification performance","01_classification.png",100)
    bars(clf,["oos_precision","oos_recall","oos_f1"],"OOS detection","02_oos.png",100)
    bars(clf,["median_ms"],"Classification latency","03_classification_latency.png",ylabel="Median ms")
    bars(chat,["median_ms"],"End-to-end latency","04_chat_latency.png",ylabel="Median ms")
    if not chat.empty:
        usage=pd.DataFrame({m:v["all"] for m,v in chat.by_scope.items()}).T
        bars(usage,["input_tokens","output_tokens"],"Token consumption","05_tokens.png",ylabel="Tokens")
        cost=pd.DataFrame({"cost":usage.api_cost,"accuracy":chat.intent_correctness}).dropna()
        if not cost.empty:
            ax=cost.plot.scatter(x="cost",y="accuracy",title="Accuracy–cost trade-off")
            for label,r in cost.iterrows():
                ax.annotate(label,(r.cost,r.accuracy))
            ax.figure.tight_layout()
            ax.figure.savefig(figures/"06_accuracy_cost.png",dpi=300)
            plt.close(ax.figure)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    plots(parser.parse_args().directory)
