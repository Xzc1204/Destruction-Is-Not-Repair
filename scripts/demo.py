"""Check the eight Dreamer interventions with synthetic one-element leaves."""

from interventions.components import owner
from interventions.intervention import AUXILIARY, CUBE, splice, synthetic_pair


def main():
    source, adapted = synthetic_pair()
    print("Synthetic parameters only. 0 = source, 1 = adapted.")
    print("Arm            E R P N   Adapted forward leaves / 104")
    for arm in (*CUBE, *AUXILIARY):
        result = splice(source, adapted, arm, counters="source")
        grouped = {g: set() for g in "ERPN"}
        count = 0
        for name, value in result["params"].items():
            group = owner(name)
            if group != "OPT":
                grouped[group].add(int(value.item()))
                count += int(value.item())
        bits = []
        for values in grouped.values():
            (bit,) = values
            bits.append(str(bit))
        print(f"{arm:14} {' '.join(bits)}   {count:3d}")


if __name__ == "__main__":
    main()
