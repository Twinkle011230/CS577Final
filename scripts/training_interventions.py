"""Pure batching helpers for controlled fine-tuning experiments."""


def make_batches(rows, rng, policy="random", batch_size=8):
    if policy == "random":
        order = list(range(len(rows)))
        rng.shuffle(order)
        return [order[i:i+batch_size] for i in range(0, len(order), batch_size)]
    if policy == "paired":
        if batch_size % 2:
            raise ValueError("Paired batches require an even batch size")
        pairs = {}
        for i, row in enumerate(rows):
            key = row["language"], row["idiom_key"]
            pair = pairs.setdefault(key, {})
            if row["label"] not in ("literal", "figurative") or row["label"] in pair:
                raise ValueError("Each idiom must have exactly one row per label")
            pair[row["label"]] = i
        if any(set(p) != {"literal", "figurative"} for p in pairs.values()):
            raise ValueError("Incomplete idiom pair")
        order = list(pairs)
        rng.shuffle(order)
        batches = []
        for start in range(0, len(order), batch_size // 2):
            batch = [pairs[key][label] for key in order[start:start+batch_size//2]
                     for label in ("literal", "figurative")]
            rng.shuffle(batch)
            batches.append(batch)
        return batches
    if policy != "balanced" or batch_size % 2:
        raise ValueError("Balanced batches require an even batch size")
    groups = [[i for i, r in enumerate(rows) if r["label"] == label]
              for label in ["literal", "figurative"]]
    if len(groups[0]) != len(groups[1]) or sum(map(len, groups)) != len(rows):
        raise ValueError("Expected a globally balanced binary dataset")
    for group in groups:
        rng.shuffle(group)
    half = batch_size // 2
    batches = []
    for start in range(0, len(groups[0]), half):
        batch = groups[0][start:start+half] + groups[1][start:start+half]
        rng.shuffle(batch)
        batches.append(batch)
    return batches
