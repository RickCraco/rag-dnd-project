"""Evaluation set: questions paired with the spells the retrieval must find.

When a question lists more than one spell, all of them are needed to answer it.
"""

eval_questions = [
    # Italian spell name, English text
    ("Quanti danni fa una palla di fuoco?", ["Fireball"]),
    ("Come funziona l'incantesimo Invisibilità?", ["Invisibility"]),
    ("Quanto dura l'incantesimo Velocità?", ["Haste"]),
    ("Cosa fa Controincantesimo?", ["Counterspell"]),
    ("Quanti dardi crea Dardo Incantato?", ["Magic Missile"]),
    # English spell name
    ("Quanti danni fa Lightning Bolt?", ["Lightning Bolt"]),
    ("Che tiro salvezza richiede Hold Person?", ["Hold Person"]),
    ("Quanto dura Mage Armor?", ["Mage Armor"]),
    ("Qual è la gittata di Eldritch Blast?", ["Eldritch Blast"]),
    ("Bless richiede concentrazione?", ["Bless"]),
    # Effect only, no spell name
    ("Come mi proteggo dai dardi magici?", ["Shield"]),
    ("Come faccio a far respirare sott'acqua tutto il gruppo?", ["Water Breathing"]),
    ("Come posso fare domande a un cadavere?", ["Speak with Dead"]),
    ("Come faccio a camminare sui muri e sul soffitto?", ["Spider Climb"]),
    ("Come apro una porta chiusa a chiave?", ["Knock"]),
    ("Come evito di farmi male cadendo da un dirupo?", ["Feather Fall"]),
    # Comparison between two spells
    ("Quale cura di più tra Cure Wounds e Healing Word?", ["Cure Wounds", "Healing Word"]),
    ("Che differenza c'è tra Invisibility e Greater Invisibility?", ["Invisibility", "Greater Invisibility"]),
    ("Fa più danni Fireball o Lightning Bolt?", ["Fireball", "Lightning Bolt"]),
    ("Che differenza c'è tra Fly e Levitate?", ["Fly", "Levitate"]),
]
