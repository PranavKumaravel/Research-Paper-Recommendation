from transformers import pipeline


class PaperSummarizer:

    def __init__(self):

        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn"
        )

    def summarize(
        self,
        text,
        max_length=200,
        min_length=80
    ):

        text = text[:3000]

        summary = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )

        return summary[0]["summary_text"]


if __name__ == "__main__":

    with open(
        "sample.txt",
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    summarizer = PaperSummarizer()

    summary = summarizer.summarize(
        text
    )

    print(summary)