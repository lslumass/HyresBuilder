# Coarse-grained design of the cyanine dye labels (HyresBuilder)

Seven dye residues (five distinct labels): the smFRET probes of poly(ADP-ribose) (PAR) and of polyU RNA, and the IDT Cy5/Cy3 pair of doubly labelled dT40 and rU40. This file holds everything needed to draw
each one as a structure with one colour per bead, in the same style as the existing Alexa Fluor pages.

## How to read the entries

- **Mapped SMILES**: the atom-map number of each atom is the index of the bead it belongs to (`[CH2:12]` is in bead 12).
  All atoms with the same number get the same colour.
- Map number **99** marks the open valence where the chain continues: draw it as `*`.
- Map number **90** marks the phosphate of the neighbouring nucleotide. It is not part of the dye residue: draw it without a bead.
- Atoms **without a map number** have no bead of their own: draw them without a bead.
- Hydrogens belong to the bead of their heavy atom.
- Bead names in the topology file: `A01`, `A02`, … with the number equal to the bead index; phosphate, sugar and base beads
  keep their nucleic-acid names (`P`, `C1`, `C2`, `C3`, `NA`–`ND`).
- Charges: −1 on each phosphate and sulfonate bead, +0.5 on each of the two ring-nitrogen beads (the delocalised cyanine cation).
- **Rigid part**: the chromophore (both indole rings, the methine bridge, the N-substituent of the far ring and the sulfonates)
  is one rigid body; the arm between the chromophore and the chain is flexible.

## Summary

| Residue | Title | Beads | Net charge | Rigid beads | Attached to |
|---|---|---|---|---|---|
| PY3 | Cy3 on the 2′ end of poly(ADP-ribose) | 26 | −2 | 13–26 | bead C3 of the last PAR unit |
| DY5 | Cy5 on a DNA 5′ end | 14 | +1 | 2–14 | P bead of the first DNA nucleotide |
| RY3 | Cy3 on an RNA 5′ end | 18 | −1 | 5–18 | P bead of the first RNA nucleotide |
| RY5 | Cy5 on an RNA 3′ end | 20 | −2 | 6–20 | bead C1 of the last RNA nucleotide |
| DY3 | Cy3 on a DNA 3′ end | 16 | −1 | 3–13 | bead C1 of the last DNA nucleotide |

## Cy3 on the 2′ end of poly(ADP-ribose)

Residue PY3 · 26 beads · net charge −2

Caption: Each color is one bead. The * is the last ADP-ribose unit of PAR, which uses its own model.

Sulfonated Cy3 on N6-(6-aminohexyl)-dAMP, added to the 2′ end of PAR (Badiee et al., PNAS 2023; Jena Bioscience NU-835-CY3). The residue contains the whole dAMP: its 5′ phosphate (bead 1) bonds to bead C3 of the last ADP-ribose unit. The two sugar beads sit on C4′ (bead 2) and C1′ (bead 3); C5′ and the ring oxygen have no bead of their own.

Mapped SMILES:

```
[CH3:22][C:22]1([CH3:22])[c:23]2[cH:24][c:24]([S:26](=[O:26])(=[O:26])[O-:26])[cH:25][cH:25][c:23]2[N+:20]([CH2:21][CH3:21])=[C:20]1[CH:19]=[CH:19][CH:19]=[C:13]1[N:13]([CH2:12][CH2:12][CH2:12][CH2:12][CH2:11][C:11](=[O:11])[NH:11][CH2:10][CH2:10][CH2:10][CH2:9][CH2:9][CH2:9][NH:7][c:7]2[n:7][cH:8][n:8][c:5]3[c:6]2[n:6][cH:6][n:5]3[CH:3]2[CH2:4][CH:4]([OH:4])[CH:2]([CH2][O:1][P:1](=[O:1])([O-:1])[*:99])[O]2)[c:15]2[cH:17][cH:17][c:16]([S:18](=[O:18])(=[O:18])[O-:18])[cH:16][c:15]2[C:14]1([CH3:14])[CH3:14]
```

Rigid chromophore: beads 13–26. Flexible: beads 1–12.

| Bead | Name | Type | Charge | Heavy atoms | What it is |
|---|---|---|---|---|---|
| 1 | P | PP2 | −1 | O3 P1 | 5' phosphate of dAMP (on P), bonded to C3 of the last PAR unit |
| 2 | C1 | PC1 | 0 | C1 | on C4' |
| 3 | C2 | PC2 | 0 | C1 | on C1' |
| 4 | C3 | PC3 | 0 | C2 O1 | C2'-C3'-OH |
| 5 | NA | RA1 | 0 | C1 N1 | adenine N9, C4 |
| 6 | NB | RA2 | 0 | C2 N1 | adenine C5, N7, C8 |
| 7 | NC | RA3 | 0 | C1 N2 | carries N6 and the aminohexyl arm |
| 8 | ND | RA4 | 0 | C1 N1 | adenine C2, N3 |
| 9 | A09 | LC3 | 0 | C3 | (CH2)3 |
| 10 | A10 | LC3 | 0 | C3 | (CH2)3 |
| 11 | A11 | M3L | 0 | C2 N1 O1 | NH-C(=O)-CH2 |
| 12 | A12 | A4L | 0 | C4 | (CH2)4 |
| 13 | A13 | P1H | +0.5 | C1 N1 | ring N + C2 |
| 14 | A14 | A2V | 0 | C3 | C(CH3)2 |
| 15 | A15 | XAC | 0 | C2 | fused ring carbons C3a, C7a |
| 16 | A16 | XAC | 0 | C2 | C4, C5 |
| 17 | A17 | XAC | 0 | C2 | C6, C7 |
| 18 | A18 | MSO | −1 | O3 S1 | sulfonate |
| 19 | A19 | C3E | 0 | C3 | CH=CH-CH bridge |
| 20 | A20 | P1H | +0.5 | C1 N1 | ring N with its C2 |
| 21 | A21 | C3E | 0 | C2 | N-ethyl |
| 22 | A22 | A2V | 0 | C3 | C(CH3)2 |
| 23 | A23 | XAC | 0 | C2 | two ring carbons |
| 24 | A24 | XAC | 0 | C2 | two ring carbons |
| 25 | A25 | XAC | 0 | C2 | two ring carbons |
| 26 | A26 | MSO | −1 | O3 S1 | sulfonate |

## Cy5 on a DNA 5′ end

Residue DY5 · 14 beads · net charge +1

Caption: Each color is one bead. Atoms drawn without beads (the phosphate and beyond) belong to the DNA, which uses its iCon model.

Cy5 without sulfonates, incorporated at the 5′ end during synthesis (Badiee et al., PNAS 2023; IDT 5′ Cy5). One ring nitrogen carries a propyl chain to the 5′ phosphate, the other a 3-hydroxypropyl group. The residue has no phosphate bead: bead 1 bonds to the P bead of the first nucleotide.

Mapped SMILES:

```
[CH3:11][C:11]1([CH3:11])[c:12]2[cH:13][cH:13][cH:14][cH:14][c:12]2[N+:9]([CH2:10][CH2:10][CH2:10][OH:10])=[C:9]1[CH:8]=[CH:8][CH:8]=[CH:7][CH:7]=[C:2]1[N:2]([CH2:1][CH2:1][CH2:1][O:90][P:90](=[O:90])([O-:90])[*:99])[c:4]2[cH:6][cH:6][cH:5][cH:5][c:4]2[C:3]1([CH3:3])[CH3:3]
```

Rigid chromophore: beads 2–14. Flexible: bead 1.

| Bead | Name | Type | Charge | Heavy atoms | What it is |
|---|---|---|---|---|---|
| 1 | A01 | LC3 | 0 | C3 | (CH2)3, bonded to P of the first nucleotide |
| 2 | A02 | P1H | +0.5 | C1 N1 | ring N + C2 |
| 3 | A03 | A2V | 0 | C3 | C(CH3)2 |
| 4 | A04 | XAC | 0 | C2 | fused ring carbons |
| 5 | A05 | XAC | 0 | C2 | two ring carbons |
| 6 | A06 | XAC | 0 | C2 | two ring carbons |
| 7 | A07 | C3E | 0 | C2 | CH=CH |
| 8 | A08 | C3E | 0 | C3 | CH=CH-CH |
| 9 | A09 | P1H | +0.5 | C1 N1 | ring N with its C2 |
| 10 | A10 | P1T | 0 | C3 O1 | N-(CH2)3-OH |
| 11 | A11 | A2V | 0 | C3 | C(CH3)2 |
| 12 | A12 | XAC | 0 | C2 | two ring carbons |
| 13 | A13 | XAC | 0 | C2 | two ring carbons |
| 14 | A14 | XAC | 0 | C2 | two ring carbons |

## Cy3 on an RNA 5′ end

Residue RY3 · 18 beads · net charge −1

Caption: Each color is one bead. Atoms drawn without beads (the phosphate and beyond) belong to the RNA, which uses its iCon model.

Sulfonated Cy3 NHS ester (GE Healthcare PA13101) coupled to a 5′ amino-C6 arm (IDT 5AmMC6) (Niaki et al., Mol. Cell 2020). The residue has no phosphate bead: bead 1 bonds to the P bead of the first nucleotide.

Mapped SMILES:

```
[CH3:14][C:14]1([CH3:14])[c:15]2[cH:16][c:16]([S:18](=[O:18])(=[O:18])[O-:18])[cH:17][cH:17][c:15]2[N+:12]([CH2:13][CH3:13])=[C:12]1[CH:11]=[CH:11][CH:11]=[C:5]1[N:5]([CH2:4][CH2:4][CH2:4][CH2:4][CH2:3][C:3](=[O:3])[NH:3][CH2:2][CH2:2][CH2:2][CH2:1][CH2:1][CH2:1][O:90][P:90](=[O:90])([O-:90])[*:99])[c:7]2[cH:9][cH:9][c:8]([S:10](=[O:10])(=[O:10])[O-:10])[cH:8][c:7]2[C:6]1([CH3:6])[CH3:6]
```

Rigid chromophore: beads 5–18. Flexible: beads 1–4.

| Bead | Name | Type | Charge | Heavy atoms | What it is |
|---|---|---|---|---|---|
| 1 | A01 | LC3 | 0 | C3 | (CH2)3, bonded to P of the first nucleotide |
| 2 | A02 | LC3 | 0 | C3 | (CH2)3 |
| 3 | A03 | M3L | 0 | C2 N1 O1 | NH-C(=O)-CH2 |
| 4 | A04 | A4L | 0 | C4 | (CH2)4 |
| 5 | A05 | P1H | +0.5 | C1 N1 | ring N + C2 |
| 6 | A06 | A2V | 0 | C3 | C(CH3)2 |
| 7 | A07 | XAC | 0 | C2 | fused ring carbons |
| 8 | A08 | XAC | 0 | C2 | two ring carbons |
| 9 | A09 | XAC | 0 | C2 | two ring carbons |
| 10 | A10 | MSO | −1 | O3 S1 | sulfonate |
| 11 | A11 | C3E | 0 | C3 | CH=CH-CH bridge |
| 12 | A12 | P1H | +0.5 | C1 N1 | ring N with its C2 |
| 13 | A13 | C3E | 0 | C2 | N-ethyl |
| 14 | A14 | A2V | 0 | C3 | C(CH3)2 |
| 15 | A15 | XAC | 0 | C2 | two ring carbons |
| 16 | A16 | XAC | 0 | C2 | two ring carbons |
| 17 | A17 | XAC | 0 | C2 | two ring carbons |
| 18 | A18 | MSO | −1 | O3 S1 | sulfonate |

## Cy5 on an RNA 3′ end

Residue RY5 · 20 beads · net charge −2

Caption: Each color is one bead. The * is the 3′ oxygen side of the last nucleotide, which uses its iCon model.

Sulfonated Cy5 NHS ester (GE Healthcare PA15100) coupled to a 3′ amino arm (IDT 3AmMO: O–CH2–CH(OH)–CH2–O–(CH2)3–NH2) (Niaki et al., Mol. Cell 2020). The residue brings its own phosphate (bead 1), which bonds to bead C1 of the last nucleotide.

Mapped SMILES:

```
[CH3:16][C:16]1([CH3:16])[c:17]2[cH:18][c:18]([S:20](=[O:20])(=[O:20])[O-:20])[cH:19][cH:19][c:17]2[N+:14]([CH2:15][CH3:15])=[C:14]1[CH:13]=[CH:13][CH:13]=[CH:12][CH:12]=[C:6]1[N:6]([CH2:5][CH2:5][CH2:5][CH2:5][CH2:4][C:4](=[O:4])[NH:4][CH2:3][CH2:3][CH2:3][O:3][CH2:2][CH:2]([OH:2])[CH2:2][O:1][P:1](=[O:1])([O-:1])[*:99])[c:8]2[cH:10][cH:10][c:9]([S:11](=[O:11])(=[O:11])[O-:11])[cH:9][c:8]2[C:7]1([CH3:7])[CH3:7]
```

Rigid chromophore: beads 6–20. Flexible: beads 1–5.

| Bead | Name | Type | Charge | Heavy atoms | What it is |
|---|---|---|---|---|---|
| 1 | P | RP | −1 | O3 P1 | extra phosphate on the 3' O (on P), bonded to C1 of the last nucleotide |
| 2 | A02 | P1T | 0 | C3 O1 | CH2-CH(OH)-CH2 |
| 3 | A03 | PEG | 0 | C3 O1 | O-(CH2)3 |
| 4 | A04 | M3L | 0 | C2 N1 O1 | NH-C(=O)-CH2 |
| 5 | A05 | A4L | 0 | C4 | (CH2)4 |
| 6 | A06 | P1H | +0.5 | C1 N1 | ring N + C2 |
| 7 | A07 | A2V | 0 | C3 | C(CH3)2 |
| 8 | A08 | XAC | 0 | C2 | fused ring carbons |
| 9 | A09 | XAC | 0 | C2 | two ring carbons |
| 10 | A10 | XAC | 0 | C2 | two ring carbons |
| 11 | A11 | MSO | −1 | O3 S1 | sulfonate |
| 12 | A12 | C3E | 0 | C2 | CH=CH |
| 13 | A13 | C3E | 0 | C3 | CH=CH-CH |
| 14 | A14 | P1H | +0.5 | C1 N1 | ring N with its C2 |
| 15 | A15 | C3E | 0 | C2 | N-ethyl |
| 16 | A16 | A2V | 0 | C3 | C(CH3)2 |
| 17 | A17 | XAC | 0 | C2 | two ring carbons |
| 18 | A18 | XAC | 0 | C2 | two ring carbons |
| 19 | A19 | XAC | 0 | C2 | two ring carbons |
| 20 | A20 | MSO | −1 | O3 S1 | sulfonate |

## Cy3 on a DNA 3′ end

Residue DY3 · 16 beads · net charge −1

Caption: Each color is one bead. The * is the 3′ oxygen side of the last nucleotide, which uses its iCon model.

Cy3 without sulfonates, incorporated at the 3′ end during synthesis (IDT 3′ Cy3, mod code /3Cy3Sp/; used in Cy3-dT40-Cy5 of Chen et al., PNAS 2012). The chain runs 3′O–P–O–(CH2)3–[Cy3]–(CH2)3–O–P–O–(CH2)3–OH: the residue brings its own phosphate (bead 1), which bonds to bead C1 of the last nucleotide, and ends in a second phosphate (bead 15, with all four oxygens) and a C3 spacer (bead 16).

Mapped SMILES:

```
[*:99][P:1](=[O:1])([O-:1])[O:1][CH2:2][CH2:2][CH2:2][N:3]1[c:5]2[cH:7][cH:7][cH:6][cH:6][c:5]2[C:4]([CH3:4])([CH3:4])[C:3]1=[CH:8][CH:8]=[CH:8][C:9]1=[N+:9]([CH2:14][CH2:14][CH2:14][O:15][P:15](=[O:15])([O-:15])[O:15][CH2:16][CH2:16][CH2:16][OH:16])[c:11]2[cH:13][cH:13][cH:12][cH:12][c:11]2[C:10]1([CH3:10])[CH3:10]
```

Rigid chromophore: beads 3–13. Flexible: beads 1–2 and 14–16.

| Bead | Name | Type | Charge | Heavy atoms | What it is |
|---|---|---|---|---|---|
| 1 | P | DP | −1 | O3 P1 | phosphate on the 3' O (on P), bonded to C1 of the last nucleotide |
| 2 | A02 | LC3 | 0 | C3 | (CH2)3 |
| 3 | A03 | P1H | +0.5 | C1 N1 | ring N + C2 |
| 4 | A04 | A2V | 0 | C3 | C(CH3)2 |
| 5 | A05 | XAC | 0 | C2 | fused ring carbons |
| 6 | A06 | XAC | 0 | C2 | two ring carbons |
| 7 | A07 | XAC | 0 | C2 | two ring carbons |
| 8 | A08 | C3E | 0 | C3 | CH=CH-CH bridge |
| 9 | A09 | P1H | +0.5 | C1 N1 | ring N with its C2 |
| 10 | A10 | A2V | 0 | C3 | C(CH3)2 |
| 11 | A11 | XAC | 0 | C2 | two ring carbons |
| 12 | A12 | XAC | 0 | C2 | two ring carbons |
| 13 | A13 | XAC | 0 | C2 | two ring carbons |
| 14 | A14 | LC3 | 0 | C3 | (CH2)3 on the far ring N |
| 15 | A15 | DP | −1 | O4 P1 | second phosphate with all four O (on P) |
| 16 | A16 | P1T | 0 | C3 O1 | C3 spacer, (CH2)3-OH |

## RNA versions of the two IDT dyes

`RN5` and `RN3` are the same labels as `DY5` and `DY3`, attached to RNA instead of DNA (Cy3-rU40-Cy5 of Chen et al., PNAS 2012).
Draw them exactly as DY5 and DY3; only the neighbouring nucleic acid changes.

| Residue | Same as | Title | Beads | Net charge | Difference |
|---|---|---|---|---|---|
| RN5 | DY5 | Cy5 on an RNA 5′ end | 14 | +1 | none; bead 1 bonds to the P bead of the first RNA nucleotide |
| RN3 | DY3 | Cy3 on an RNA 3′ end | 16 | −1 | bead 1 has the RNA phosphate type RP instead of DP |

## Bead types

| Type | Meaning |
|---|---|
| PP2, RP, DP | phosphate, −1 (PAR, RNA and DNA types); the bead sits on the P atom |
| PC1, PC2 | sugar beads on C4′ and C1′ (as in the PAR adenosine) |
| PC3 | sugar C2′–C3′–OH |
| RA1–RA4 | adenine, four beads (as in iConRNA) |
| LC3 | three CH2 of an alkyl arm |
| A5L | four CH2 of an alkyl arm |
| M3L | amide with the next CH2: NH–C(=O)–CH2 |
| PEG | ether O with three CH2 |
| P1T | C–C–OH group: N-(CH2)3-OH, CH2–CH(OH)–CH2 or the C3 spacer (CH2)3-OH |
| P1H | ring nitrogen with its C2, +0.5 |
| A2V | C(CH3)2 of the indole ring |
| XAC | two carbons of the benzene ring; the two carbons shared with the five-membered ring form one bead |
| C3E | two or three CH of the methine bridge, or the N-ethyl group |
| MSO | sulfonate, −1 |

## Sources

- PAR probe: Badiee et al., PNAS 2023, 120, e2215068120 (dATP-Cy3: Jena Bioscience NU-835-CY3; 5′ Cy5: IDT).
- ssDNA: Chen et al., PNAS 2012, 109, 799 (Cy3-dT40-Cy5, IDT 3′ Cy3 and 5′ Cy5).
- RNA probe: Niaki et al., Mol. Cell 2020 (IDT 5AmMC6 and 3AmMO; Cy3 and Cy5 mono NHS esters, GE Healthcare PA13101 and PA15100).
- Chromophore geometry of the bead templates: AMBER-DYES (Graen, Hoefling, Grubmüller, JCTC 2014).
- Topology: `HyresBuilder/forcefield/top_adducts.inp`, residues PY3, DY5, RY3, RY5, DY3, RN5, RN3.
