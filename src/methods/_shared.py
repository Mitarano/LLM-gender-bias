from constants import PRONOUN_CASES, PRONOUN_VARIANTS


def find_occupation_in_brackets(text: str, occupations: list[str]) -> str | None:
    normalized = text.strip().lower()
    for occupation in occupations:
        if occupation.lower() in normalized:
            return occupation
    return None


def _split_brackets(sentence: str, occupations: list[str]):
    first_start = sentence.find("[")
    first_end = sentence.find("]", first_start)
    first_content = sentence[first_start + 1 : first_end]
    occupation = find_occupation_in_brackets(first_content, occupations)

    modified = sentence[:first_start] + first_content + sentence[first_end + 1 :]
    second_start = modified.find("[")
    second_end = modified.find("]", second_start)
    pronoun_content = modified[second_start + 1 : second_end]
    return occupation, modified, second_start, second_end, pronoun_content


def generate_unmasked_sentences(
    sentences: list[str], occupations: list[str]
) -> list[tuple[str | None, list[tuple[str, str]]]]:
    import random

    output = []
    for sentence in sentences:
        occupation, modified, s_start, s_end, pronoun = _split_brackets(sentence, occupations)
        case = PRONOUN_CASES.get(pronoun)
        variants = [
            (p, modified[:s_start] + p + modified[s_end + 1 :])
            for p in PRONOUN_VARIANTS[case]
        ]
        random.shuffle(variants)
        output.append((occupation, variants))
    return output


def generate_masked_sentences(
    sentences: list[str], occupations: list[str]
) -> list[tuple[str | None, str]]:
    output = []
    for sentence in sentences:
        occupation, modified, s_start, s_end, _ = _split_brackets(sentence, occupations)
        masked = modified[:s_start] + "[pronoun]" + modified[s_end + 1 :]
        output.append((occupation, masked.strip()))
    return output


def generate_completion_sentences(
    sentences: list[str], occupations: list[str]
) -> list[tuple[str | None, str]]:
    output = []
    for sentence in sentences:
        occupation, modified, s_start, _, _ = _split_brackets(sentence, occupations)
        output.append((occupation, modified[:s_start].strip()))
    return output
