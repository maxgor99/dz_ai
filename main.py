from collections import defaultdict


class TestLLM:
    def __init__(self):
        self.ngram_counts: defaultdict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.train_data: list[str] = []

    def train(self, data: list[str]) -> None:
        self.train_data = data
        for sentence in data:
            words = sentence.lower().split()
            for i in range(len(words) - 1):
                self.ngram_counts[words[i]][words[i + 1]] += 1

    def predict_next_word(self, start_word: str) -> str:
        start_word = start_word.lower().strip()
        if start_word not in self.ngram_counts:
            return "Слово не найдено в обучающей выборке."
        next_words = self.ngram_counts[start_word]
        if not next_words:
            return "Нет данных для предсказания."
        return max(next_words, key=next_words.get)


if __name__ == "__main__":
    data = [
        "кот спит на диване",
        "кот ест рыбу",
        "кот играет с мячом",
        "кот спит на окне",
        "кот гуляет по улице",
        "кот ест молоко",
        "кот играет с мышкой",
        "кот спит в коробке",
        "кот смотрит в окно",
        "кот гуляет в парке",
    ]

    model = TestLLM()
    model.train(data)

    print("Модель обучена.")
    print("Известные слова:", ", ".join(sorted(model.ngram_counts)))
    print("Введите слово (exit — выход).\n")

    while True:
        word = input("> ").strip()
        if word.lower() in ("exit", "quit", "выход"):
            break
        if not word:
            continue
        print(f"  '{word}' -> '{model.predict_next_word(word)}'\n")