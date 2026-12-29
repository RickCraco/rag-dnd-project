def split_spells(text: str) -> list[str]:
    """Splits spells into chunks"""
    rows = text.splitlines()
    starts = []
    chunks = []

    for i, row in enumerate(rows):
        if row.startswith("Casting Time:"):
            starts.append(i - 2)

    for pos, start in enumerate(starts):
        if pos == len(starts) - 1:
            spell_rows = rows[start:]
        else:
            spell_rows = rows[start:starts[pos + 1]]
    
        chunks.append("\n".join(spell_rows))

    return chunks