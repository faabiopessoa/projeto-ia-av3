def load_arff(path):
    data = []
    labels = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data_section = False

        for line in f:
            line = line.strip()

            if line.lower() == "@data":
                data_section = True
                continue

            if not data_section or not line:
                continue

            parts = line.split(",")
            *features, label = parts

            data.append([float(x) for x in features])
            labels.append(label)

    return data, labels
