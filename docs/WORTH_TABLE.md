# Worth table

Made 2026-11-23T06:10 by `python -m benchmarks.worth_table` (WORTH_PLAN.md Step 5): `SearchEngine/worth.py` on Gate W1's 36 calibration teams (the bench set's cost-sample teams at commit `d86ad50`, four per split with two members or more), 60 sub-battles per fight at 3000 iterations, D_REF 0.0290. The raw details are in `NeuralNetwork/data/worth_members.json`.

How to read it. Worth 100 is an average member, the cap is 400, and a death costs 0.10 + 0.33 · worth / 100 of a win. A worth is how much the rest of the run suffers without that member, relative to the party it's in: the fights are the trainer, its split's bosses and 3 strongest regulars, then every later split's bosses, each played as 3v3 sub-battles. "This split" and "Later" add up to the worth before rounding and the cap. Later splits use the party as it would be by then (the split's level cap, the evolutions it can have, its best set). "Matters most in": the fights where the sub-battles it's in beat the ones it sits out by the most, in value (1 is a clean win). "Best partner": the member it adds the most with, on the worth scale. The Champion split's teams read near 0: those bench teams can't win there, so no member changes the result (`KNOWN_GAPS.md`), and the training spread leaves them out.

## Against the training spread

`NeuralNetwork/data/worth_spread.json` is the 2026-11-19 calibration's 125 members outside the Champion split, sorted. Today's run of the same members, sorted the same way, has the same value at 125 of 125 places, mean difference 0.0.

|  | members | 10% | 25% | 50% | 75% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| worth_spread.json (2026-11-19) | 125 | 13 | 36 | 93 | 158 | 251 | 400 |
| today (2026-11-23) | 125 | 13 | 36 | 93 | 158 | 251 | 400 |

## By split

| Split | members | mean worth | max | seconds per team |
| --- | --- | --- | --- | --- |
| Roark | 11 | 159 | 368 | 1044 |
| Gardenia | 20 | 102 | 251 | 2464 |
| Fantina | 16 | 108 | 270 | 1187 |
| Maylene | 14 | 127 | 322 | 751 |
| Wake | 13 | 111 | 400 | 761 |
| Byron | 15 | 125 | 364 | 695 |
| Candice | 16 | 96 | 400 | 662 |
| Volkner | 20 | 86 | 314 | 717 |
| Champion | 16 | 2 | 13 | 109 |

## Roark

### cost-Roark-003: before Camper Curtis 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cascoon | 10 | - | Harden, Iron Defense | 37 | 0 | 37 | Commander Jupiter 1 +0.21, Gym Leader Gardenia 1 +0.13, Elite Four Lucian 1-2 +0.00 | Dustox (Gardenia), L78 by Champion | - |
| Chimchar | 7 | - | Scratch, Leer, Ember | 355 | 0 | 355 | Lucas 3-C +0.43, Gym Leader Byron 1 +0.43, Lucas 4-C +0.42 | Monferno (Gardenia), Infernape (Maylene), L78 by Champion | - |

### cost-Roark-004: before Youngster Jonathon 1 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Turtwig | 11 | - | Withdraw, Hidden Power, Razor Leaf, Tackle | 273 | 0 | 273 | Gym Leader Byron 1 +0.81, Commander Saturn 2 +0.36, Dawn 4-C +0.32 | Grotle (Gardenia), Torterra (Fantina), L78 by Champion | - |
| Mr_mime | 14 | Miracle Seed | Confusion, Facade, Meditate, Double Slap | 146 | 30 | 116 | Youngster Jonathon 1 +0.46, Elite Four Lucian 1-3 +0.33, Barry 3-T +0.30 | L78 by Champion | - |

### cost-Roark-005: before Gym Leader Roark 1 (Chimchar, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Monferno | 16 | - | Facade, Fury Swipes, Captivate, Thunder Punch | 158 | 0 | 158 | Elite Four Aaron 2-4 +0.33, Elite Four Aaron 2-2 +0.29, Barry 7-C +0.29 | Infernape (Maylene), L78 by Champion | Psyduck +139 |
| Magby | 16 | Metal Powder | Smokescreen, Leer, Fire Spin, Will-O-Wisp | 112 | 0 | 112 | Elite Four Lucian 1-1 +0.21, Elite Four Aaron 1 +0.19, Commander Jupiter 1 +0.17 | Magmortar (Fantina), L78 by Champion | Ralts +74 |
| Ralts | 13 | - | Double Team, Disarming Voice, Lucky Chant, Zen Headbutt | 196 | 0 | 196 | Gym Leader Maylene 1 +0.41, Elite Four Bertha 1-4 +0.33, Elite Four Bertha 1-3 +0.31 | Kirlia (Gardenia), Gardevoir (Fantina), L78 by Champion | Magby +74 |
| Psyduck | 13 | - | Tail Whip, Facade, Confusion, Focus Punch | 4 | 0 | 4 | Commander Mars 2 +0.03, Commander Saturn 3 +0.02, Elite Four Lucian 1-1 +0.02 | Golduck (Fantina), L78 by Champion | Monferno +139 |
| Vaporeon | 16 | Persim Berry | Sand Attack, Quick Attack, Haze, Tackle | 43 | 0 | 43 | Elite Four Bertha 1-1 +0.19, Elite Four Bertha 1-2 +0.15, Commander Jupiter 1 +0.09 | L78 by Champion | Ralts +57 |

### cost-Roark-006: before Youngster Darius 1 (Chimchar, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Corphish | 12 | - | Harden, Leer, Bubble, Protect | 368 | 0 | 368 | Commander Saturn 1 +0.85, Elite Four Lucian 1-3 +0.56, Barry 3-C +0.46 | Crawdaunt (Fantina), L78 by Champion | - |
| Geodude | 12 | - | Tackle, Mud Sport, Rock Polish, Rock Throw | 59 | 0 | 59 | Galactic Boss Cyrus 2 +0.56, Galactic Boss Cyrus 3 +0.23, Elite Four Aaron 2-2 +0.07 | Graveler (Gardenia), Golem (Maylene), L78 by Champion | - |

## Gardenia

### cost-Gardenia-001: before Gym Leader Gardenia 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 26 | Leftovers | Stealth Rock, Captivate, Mega Drain, Seed Bomb | 251 | 0 | 251 | Lucas 4-C +0.52, Commander Jupiter 1 +0.26, Commander Saturn 1 +0.24 | Torterra (Fantina), L78 by Champion | Slowking +43 |
| Charmeleon | 26 | - | Hidden Power, Dragon Rage, Fire Fang, Bite | 183 | 2 | 182 | Galactic Boss Cyrus 2 +0.30, Commander Jupiter 2 +0.22, Commander Mars 2 +0.20 | Charizard (Maylene), L78 by Champion | Natu +40 |
| Slowking | 26 | Grip Claw | Hidden Power, Swift, Zen Headbutt, Curse | 9 | 0 | 9 | Lucas 2-P +0.03, Elite Four Flint 1-1 +0.03, Gym Leader Wake 1 +0.02 | L78 by Champion | Metang +63 |
| Metang | 26 | Shed Shell | Zen Headbutt, Confusion, Pursuit, Magnet Rise | 89 | 0 | 89 | Lucas 3-C +0.18, Elite Four Lucian 1-3 +0.18, Commander Saturn 3 +0.15 | Metagross (Byron), L78 by Champion | Slowking +63 |
| Natu | 23 | Twisted Spoon | Confusion, Air Cutter, Ominous Wind, Teleport | 34 | 0 | 34 | Elite Four Bertha 1-1 +0.24, Elite Four Bertha 1-3 +0.20, Elite Four Bertha 1-4 +0.14 | Xatu (Fantina), L78 by Champion | Grotle +42 |

### cost-Gardenia-002: before Gym Leader Gardenia 1 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 25 | Iapapa Berry | Return, Bulldoze, Mega Drain, Withdraw | 66 | 0 | 66 | Elite Four Bertha 1-4 +0.14, Commander Saturn 2 +0.13, Dawn 3-C +0.12 | Torterra (Fantina), L78 by Champion | Krabby +26 |
| Chatot | 26 | Cheri Berry | Air Cutter, Sing, Taunt, Uproar | 238 | 27 | 211 | Elite Four Aaron 2-3 +0.45, Elite Four Aaron 2-2 +0.39, Elite Four Aaron 2-4 +0.31 | L78 by Champion | Krabby +69 |
| Slowking | 24 | - | Confusion, Headbutt, Water Pulse, Zen Headbutt | 4 | 0 | 4 | Commander Saturn 1 +0.03, Elite Four Flint 1-1 +0.02, Galactic Boss Cyrus 2 +0.01 | L78 by Champion | Chatot +61 |
| Swablu | 25 | - | Pluck, Mist, Uproar, Sing | 63 | 0 | 63 | Elite Four Flint 1-3 +0.37, Elite Four Flint 1-1 +0.33, Elite Four Flint 1-4 +0.19 | Altaria (Maylene), L78 by Champion | Krabby +66 |
| Krabby | 26 | Metronome | Metal Claw, Mud Sport, Crabhammer, Protect | 93 | 0 | 93 | Elite Four Bertha 1-3 +0.31, Elite Four Flint 1-4 +0.14, Dawn 2-P +0.13 | Kingler (Fantina), L78 by Champion | Chatot +69 |

### cost-Gardenia-003: before Gym Leader Gardenia 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 26 | Lucky Punch | Endure, Captivate, Mega Drain, Seed Bomb | 47 | 0 | 47 | Commander Jupiter 1 +0.24, Galactic Boss Cyrus 1 +0.05, Commander Saturn 1 +0.05 | Torterra (Fantina), L78 by Champion | Cherubi +85 |
| Bayleef | 24 | Hard Stone | Synthesis, Reflect, Light Screen, Draining Kiss | 103 | 0 | 103 | Lucas 2-P +0.38, Elite Four Bertha 1-3 +0.35, Elite Four Bertha 1-1 +0.24 | Meganium (Fantina), L78 by Champion | Grotle +36 |
| Cherubi | 24 | - | Grass Knot, Magical Leaf, Sleep Talk, Sunny Day | 14 | 0 | 14 | Elite Four Bertha 1-1 +0.33, Elite Four Bertha 1-2 +0.24, Elite Four Bertha 1-3 +0.06 | Cherrim (Fantina), L78 by Champion | Grotle +85 |
| Shinx | 24 | - | Thunder Fang, Ice Fang, Thunderbolt, Sleep Talk | 199 | 0 | 199 | Lucas 4-C +0.31, Elite Four Lucian 1-1 +0.17, Commander Jupiter 2 +0.16 | Luxray (Fantina), L78 by Champion | Makuhita +58 |
| Makuhita | 23 | Soul Dew | Knock Off, Vital Throw, Smelling Salts, Brick Break | 114 | 0 | 114 | Elite Four Flint 1-1 +0.28, Elite Four Flint 1-3 +0.19, Elite Four Flint 1-4 +0.19 | Hariyama (Fantina), L78 by Champion | Shinx +58 |

### cost-Gardenia-004: before Gym Leader Gardenia 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 26 | Lucky Punch | Bite, Cut, Tackle, Seed Bomb | 251 | 0 | 251 | Lucas 4-C +0.46, Gym Leader Byron 1 +0.35, Elite Four Bertha 1-4 +0.30 | Torterra (Fantina), L78 by Champion | Noctowl +35 |
| Raticate | 26 | - | Hyper Fang, Cut, Swords Dance, Zen Headbutt | 67 | 0 | 67 | Elite Four Lucian 1-3 +0.20, Gym Leader Fantina 1 +0.14, Barry 7-T +0.12 | L78 by Champion | Masquerain +41 |
| Masquerain | 26 | Sea Incense | Water Sport, Air Cutter, Bubble, Psybeam | 168 | 0 | 168 | Elite Four Bertha 1-2 +0.40, Elite Four Bertha 1-1 +0.39, Commander Saturn 3 +0.27 | L78 by Champion | Raticate +41 |
| Parasect | 26 | - | Bullet Seed, Spore, Slash, Leech Life | 37 | 15 | 22 | Commander Jupiter 1 +0.09, Gym Leader Gardenia 1 +0.07, Gym Leader Wake 1 +0.03 | L78 by Champion | Noctowl +118 |
| Noctowl | 25 | - | Air Cutter, Flash, Tackle, Psycho Shift | 17 | 9 | 8 | Commander Saturn 1 +0.05, Gym Leader Gardenia 1 +0.04, Commander Mars 3 +0.03 | L78 by Champion | Parasect +118 |

## Fantina

### cost-Fantina-001: before Galactic Grunt 11 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Numel | 23 | - | Magnitude, Stealth Rock, Amnesia, Lava Plume | 183 | 0 | 183 | Gym Leader Byron 1 +0.53, Galactic Boss Cyrus 1 +0.17, Elite Four Flint 1-2 +0.15 | Camerupt (Maylene), L78 by Champion | - |
| Bibarel | 23 | Miracle Seed | Hyper Fang, Tackle, Yawn, Crunch | 49 | 13 | 36 | Elite Four Bertha 1-2 +0.17, Elite Four Bertha 1-1 +0.17, Black Belt Kyle 1 +0.15 | L78 by Champion | - |
| Huntail | 21 | - | Feint Attack, Water Pulse, Screech, Rest | 20 | 0 | 20 | Lucas 3-C +0.16, Elite Four Bertha 1-4 +0.06, Barry 3-T +0.05 | L78 by Champion | - |
| Rotom | 24 | Silk Scarf | Sucker Punch, Ominous Wind, Uproar, Facade | 109 | 18 | 91 | Lucas 4-C +0.26, Commander Saturn 1 +0.18, Elite Four Aaron 2-1 +0.15 | L78 by Champion | - |

### cost-Fantina-002: before Ruin Maniac Gerald 1 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prinplup | 23 | - | Bubble, Metal Claw, Peck, Tackle | 131 | 0 | 131 | Galactic Boss Cyrus 1 +0.24, Commander Mars 2 +0.22, Elite Four Bertha 1-4 +0.18 | Empoleon (Maylene), L78 by Champion | Haunter +121 |
| Slakoth | 23 | Muscle Band | Focus Punch, Crush Claw, Aerial Ace, Encore | 156 | 0 | 156 | Elite Four Flint 1-1 +0.31, Barry 4-P +0.24, Elite Four Flint 1-4 +0.21 | Slaking (Maylene), L78 by Champion | Haunter +109 |
| Caterpie | 27 | - | Tackle, String Shot, Bug Bite, Snore | 29 | 0 | 29 | Gym Leader Maylene 1 +0.11, Elite Four Flint 1-1 +0.03, Elite Four Bertha 1-2 +0.03 | Butterfree (Maylene), L78 by Champion | Absol +162 |
| Clefairy | 22 | - | Draining Kiss, Defense Curl, Body Slam, Reflect | 27 | 17 | 10 | Black Belt Kyle 1 +0.23, Champion Cynthia 1-2 +0.06, Gym Leader Wake 1 +0.03 | Clefable (Maylene), L78 by Champion | Absol +86 |
| Absol | 25 | - | Pursuit, Knock Off, Taunt, Swords Dance | 87 | 20 | 67 | Elite Four Lucian 1-1 +0.34, Ruin Maniac Gerald 1 +0.26, Elite Four Lucian 1-2 +0.17 | L78 by Champion | Caterpie +162 |
| Haunter | 27 | - | Endure, Night Shade, Shadow Punch, Shadow Ball | 270 | 35 | 236 | Elite Four Lucian 1-3 +0.60, Lucas 4-T +0.38, Elite Four Bertha 1-1 +0.35 | Gengar (Maylene), L78 by Champion | Prinplup +121 |

### cost-Fantina-003: before Commander Jupiter 1 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 28 | - | Bite, Bulldoze, Withdraw, Seed Bomb | 45 | 15 | 31 | Black Belt Kyle 1 +0.20, Elite Four Bertha 1-1 +0.17, Elite Four Bertha 1-3 +0.13 | Torterra (Maylene), L78 by Champion | - |
| Gabite | 26 | - | Sand Attack, Sandstorm, Dig, Attract | 248 | 0 | 248 | Elite Four Flint 1-1 +0.59, Elite Four Flint 1-2 +0.53, Elite Four Flint 1-3 +0.52 | Garchomp (Byron), L78 by Champion | - |
| Monferno | 26 | Black Sludge | Endure, Flame Wheel, Mud-Slap, Swift | 143 | 0 | 143 | Dawn 3-C +0.39, Barry 3-T +0.26, Galactic Boss Cyrus 1 +0.17 | Infernape (Maylene), L78 by Champion | - |
| Pidgeotto | 25 | Deep Sea Scale | Aerial Ace, Captivate, Feather Dance, Substitute | 25 | 2 | 23 | Barry 4-T +0.18, Elite Four Bertha 1-4 +0.06, Barry 5-T +0.06 | Pidgeot (Maylene), L78 by Champion | - |

### cost-Fantina-004: before Commander Jupiter 1 (Chimchar, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Monferno | 29 | Aspear Berry | Flame Wheel, Fury Swipes, Fake Out, Flamethrower | 131 | 0 | 130 | Elite Four Aaron 2-2 +0.27, Gym Leader Byron 1 +0.24, Barry 7-C +0.24 | Infernape (Maylene), L78 by Champion | - |
| Hitmonlee | 29 | - | Revenge, Rock Slide, Jump Kick, Facade | 79 | 25 | 55 | Black Belt Kyle 1 +0.33, Lucas 4-P +0.16, Galactic Boss Cyrus 2 +0.12 | L78 by Champion | - |

## Maylene

### cost-Maylene-001: before Pokéfan Rebekah 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 27 | Bright Powder | Razor Leaf, Solar Beam, Mega Drain, Seed Bomb | 147 | 0 | 147 | Elite Four Flint 1-2 +0.28, Gym Leader Byron 1 +0.27, Elite Four Bertha 1-4 +0.19 | Torterra (Wake), L78 by Champion | - |
| Pidgeotto | 29 | Soft Sand | Air Cutter, Feather Dance, Uproar, Air Slash | 322 | 0 | 322 | Elite Four Aaron 2-2 +0.62, Commander Jupiter 2 +0.46, Elite Four Aaron 2-3 +0.39 | Pidgeot (Wake), L78 by Champion | - |
| Ludicolo | 30 | Life Orb | Astonish, Bullet Seed, Mega Drain, Nature Power | 35 | 24 | 11 | Pokéfan Rebekah 1 +0.28, Gym Leader Volkner 1 +0.03, Galactic Boss Cyrus 1 +0.01 | L78 by Champion | - |

### cost-Maylene-002: before Gym Leader Maylene 1 (Chimchar, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Infernape | 36 | - | Flamethrower, Fury Swipes, Close Combat, Grass Knot | 173 | 0 | 173 | Barry 7-C +0.24, Galactic Boss Cyrus 2 +0.22, Barry 5-C +0.20 | L78 by Champion | Ampharos +73 |
| Ampharos | 38 | - | Take Down, Thunder Punch, Dragon Pulse, Cotton Spore | 56 | 0 | 56 | Galactic Boss Cyrus 1 +0.13, Elite Four Flint 1-2 +0.08, Commander Mars 2 +0.08 | L78 by Champion | Infernape +73 |
| Wigglytuff | 39 | - | Flash, Disable, Double Slap, Hyper Voice | 48 | 0 | 48 | Elite Four Bertha 1-3 +0.20, Elite Four Bertha 1-4 +0.15, Elite Four Bertha 1-1 +0.15 | L78 by Champion | Machamp +86 |
| Machamp | 38 | Soft Sand | Toxic, Captivate, Counter, Bulk Up | 104 | 0 | 104 | Elite Four Aaron 2-2 +0.27, Elite Four Bertha 1-4 +0.16, Gym Leader Byron 1 +0.11 | L78 by Champion | Wigglytuff +86 |
| Koffing | 36 | - | Gyro Ball, Haze, Lava Plume, Destiny Bond | 3 | 0 | 3 | Elite Four Bertha 1-1 +0.03, Champion Cynthia 1-4 +0.02, Elite Four Aaron 2-2 +0.01 | Weezing (Wake), L78 by Champion | Infernape +46 |

### cost-Maylene-003: before Jogger Raul 1 (Piplup, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prinplup | 32 | Full Incense | Growl, Icy Wind, Scald, Water Sport | 70 | 0 | 70 | Elite Four Bertha 1-2 +0.26, Elite Four Bertha 1-1 +0.18, Commander Saturn 2 +0.11 | Empoleon (Wake), L78 by Champion | - |
| Onix | 28 | Iapapa Berry | Rage, Dig, Rock Throw, Payback | 128 | 39 | 89 | Jogger Raul 1 +0.45, Galactic Boss Cyrus 1 +0.38, Elite Four Bertha 1-4 +0.19 | Steelix (Wake), L78 by Champion | - |
| Swellow | 29 | - | Substitute, Aerial Ace, Swagger, Captivate | 94 | 1 | 94 | Barry 7-P +0.21, Elite Four Lucian 1-4 +0.11, Barry 6-P +0.11 | L78 by Champion | - |
| Trapinch | 28 | - | Rock Slide, Dig, Crunch, Signal Beam | 164 | 0 | 164 | Elite Four Lucian 1-2 +0.31, Elite Four Bertha 1-3 +0.28, Elite Four Flint 1-2 +0.20 | Vibrava (Wake), Flygon (Byron), L78 by Champion | - |

### cost-Maylene-004: before Gym Leader Maylene 1 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 37 | - | Scald, Fury Attack, Mist, Peck | 302 | 0 | 302 | Galactic Boss Cyrus 1 +0.70, Elite Four Bertha 1-2 +0.54, Gym Leader Byron 1 +0.47 | L78 by Champion | - |
| Mr_mime | 39 | - | Psych Up, Psychic, Trick, Nasty Plot | 135 | 11 | 124 | Elite Four Lucian 1-2 +0.36, Elite Four Lucian 1-3 +0.31, Elite Four Lucian 1-4 +0.26 | L78 by Champion | - |

## Wake

### cost-Wake-001: before Gym Leader Wake 1 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Torterra | 41 | - | Leech Seed, Earthquake, Crunch, Body Slam | 163 | 0 | 163 | Elite Four Bertha 1-1 +0.29, Gym Leader Byron 1 +0.26, Elite Four Bertha 1-3 +0.23 | L78 by Champion | - |
| Wailmer | 44 | Scope Lens | Zen Headbutt, Body Slam, Aqua Ring, Bounce | 37 | 0 | 37 | Elite Four Bertha 1-1 +0.23, Commander Saturn 3 +0.09, Elite Four Bertha 1-2 +0.08 | Wailord (Byron), L78 by Champion | - |
| Combee | 44 | - | Sweet Scent, Gust, Bug Bite, Bug Buzz | 1 | 0 | 1 | Elite Four Aaron 2-2 +0.02, Elite Four Aaron 2-4 +0.01 | L78 by Champion | - |
| Skuntank | 42 | - | Sucker Punch, Night Slash, Payback, Fury Cutter | 140 | 0 | 140 | Commander Saturn 2 +0.22, Dawn 4-C +0.19, Elite Four Lucian 1-1 +0.15 | L78 by Champion | - |

### cost-Wake-002: before Tuber Chelsea 1 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 38 | - | Scald, Fury Attack, Mist, Swagger | 400 | 147 | 356 | Tuber Chelsea 1 +0.75, Fisherman Juan 1 +0.69, Gym Leader Byron 1 +0.51 | L78 by Champion | - |
| Swellow | 36 | - | Reversal, Agility, Aerial Ace, Air Slash | 3 | 0 | 3 | Lucas 4-T +0.03, Elite Four Lucian 1-2 +0.01, Elite Four Lucian 1-3 +0.00 | L78 by Champion | - |

### cost-Wake-003: before Gym Leader Wake 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Torterra | 41 | - | Leech Seed, Earthquake, Crunch, Superpower | 221 | 0 | 221 | Elite Four Bertha 1-3 +0.37, Elite Four Bertha 1-1 +0.29, Elite Four Bertha 1-4 +0.25 | L78 by Champion | - |
| Bastiodon | 44 | - | Rock Tomb, Ancient Power, Torment, Iron Tail | 48 | 0 | 48 | Galactic Boss Cyrus 1 +0.20, Galactic Boss Cyrus 2 +0.19, Elite Four Aaron 2-2 +0.07 | L78 by Champion | - |
| Drapion | 43 | White Herb | Swords Dance, Sludge Bomb, Night Slash, Scary Face | 62 | 0 | 62 | Commander Saturn 3 +0.17, Elite Four Lucian 1-1 +0.14, Gym Leader Byron 1 +0.10 | L78 by Champion | - |
| Lapras | 42 | Black Belt | Safeguard, Dragon Pulse, Drill Run, Roar | 61 | 0 | 61 | Elite Four Bertha 1-1 +0.25, Elite Four Bertha 1-4 +0.18, Elite Four Bertha 1-2 +0.13 | L78 by Champion | - |

### cost-Wake-005: before Tuber Jared 1 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grotle | 39 | - | Snore, Leech Seed, Crunch, Body Slam | 194 | 3 | 191 | Gym Leader Byron 1 +0.25, Commander Saturn 2 +0.22, Dawn 4-C +0.21 | Torterra (Byron), L78 by Champion | - |
| Cascoon | 36 | - | Harden, Iron Defense | 2 | 0 | 2 | Elite Four Bertha 1-3 +0.02, Elite Four Lucian 1-2 +0.01, Galactic Boss Cyrus 1 +0.01 | Dustox (Byron), L78 by Champion | - |
| Swablu | 34 | - | Natural Gift, Take Down, Mist, Refresh | 115 | 0 | 115 | Elite Four Flint 1-1 +0.18, Elite Four Aaron 2-2 +0.17, Gym Leader Volkner 1 +0.15 | Altaria (Byron), L78 by Champion | - |

## Byron

### cost-Byron-001: before Worker Brendon 1 (Piplup, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 46 | Sticky Barb | Mist, Flash Cannon, Whirlpool, Yawn | 84 | 15 | 68 | Elite Four Bertha 1-2 +0.33, Commander Mars 2 +0.21, Commander Saturn 2 +0.15 | L78 by Champion | - |
| Beedrill | 45 | - | False Swipe, X-Scissor, Poison Jab, Megahorn | 243 | 51 | 193 | Elite Four Lucian 1-3 +0.49, Worker Brendon 1 +0.44, Champion Cynthia 1-4 +0.28 | L78 by Champion | - |

### cost-Byron-002: before Gym Leader Byron 1 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Torterra | 51 | Razor Claw | Crunch, Hidden Power, Synthesis, Giga Drain | 21 | 0 | 21 | Elite Four Bertha 1-1 +0.06, Commander Jupiter 2 +0.05, Commander Saturn 2 +0.04 | L78 by Champion | Dodrio +187 |
| Dodrio | 49 | Chilan Berry | Acupressure, Mirror Move, Swords Dance, Endeavor | 364 | 0 | 364 | Elite Four Aaron 2-4 +0.49, Elite Four Lucian 1-2 +0.35, Elite Four Aaron 2-2 +0.31 | L78 by Champion | Torterra +187 |
| Treecko | 51 | Mystic Water | Crunch, Screech, Endeavor, Leaf Storm | 39 | 0 | 39 | Elite Four Bertha 1-3 +0.16, Elite Four Bertha 1-1 +0.13, Elite Four Bertha 1-2 +0.11 | Sceptile (Candice), L78 by Champion | Nidoqueen +145 |
| Nidoqueen | 52 | - | Poison Sting, Brick Break, Earth Power, Earthquake | 85 | 29 | 56 | Elite Four Flint 1-1 +0.08, Gym Leader Byron 1 +0.07, Galactic Boss Cyrus 2 +0.07 | L78 by Champion | Treecko +145 |
| Espeon | 52 | Iron Ball | Extrasensory, Aura Sphere, Tackle, Captivate | 71 | 0 | 71 | Elite Four Lucian 1-1 +0.15, Champion Cynthia 1-4 +0.13, Gym Leader Candice 1 +0.09 | L78 by Champion | Nidoqueen +54 |

### cost-Byron-003: before Gym Leader Byron 1 (Chimchar, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Infernape | 49 | Metal Powder | Close Combat, Fake Out, Mach Punch, Leer | 196 | 5 | 191 | Barry 6-C +0.22, Elite Four Aaron 2-3 +0.17, Galactic Boss Cyrus 2 +0.15 | L78 by Champion | - |
| Steelix | 51 | Sea Incense | Crunch, Ice Fang, Double-Edge, Sandstorm | 13 | 0 | 13 | Elite Four Aaron 2-2 +0.13, Elite Four Aaron 2-4 +0.09, Champion Cynthia 1-4 +0.03 | L78 by Champion | - |
| Golduck | 49 | - | Psychic, Focus Punch, Sleep Talk, Amnesia | 94 | 0 | 94 | Elite Four Flint 1-1 +0.24, Elite Four Bertha 1-2 +0.19, Elite Four Flint 1-3 +0.17 | L78 by Champion | - |
| Cherrim | 52 | Lum Berry | Secret Power, Lucky Chant, Healing Wish, Solar Beam | 157 | 1 | 157 | Lucas 4-P +0.41, Elite Four Bertha 1-3 +0.29, Elite Four Bertha 1-4 +0.26 | L78 by Champion | - |

### cost-Byron-004: before Hiker Maurice 1 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 46 | - | Mist, Flash Cannon, Whirlpool, Yawn | 261 | 128 | 132 | Hiker Maurice 1 +0.78, Black Belt Ricky 1 +0.31, Elite Four Bertha 1-1 +0.30 | L78 by Champion | - |
| Kricketune | 49 | Muscle Band | Fury Cutter, Bug Buzz, Mud-Slap, Knock Off | 16 | 5 | 11 | Elite Four Lucian 1-2 +0.19, Elite Four Bertha 1-4 +0.05, Elite Four Lucian 1-3 +0.05 | L78 by Champion | - |
| Electivire | 47 | - | Screech, Protect, Flash, Wild Charge | 209 | 2 | 207 | Galactic Boss Cyrus 2 +0.43, Elite Four Flint 1-4 +0.26, Galactic Boss Cyrus 3 +0.24 | L78 by Champion | - |
| Sudowoodo | 46 | - | Sucker Punch, Double-Edge, Stone Edge, Earth Power | 25 | 0 | 25 | Elite Four Flint 1-4 +0.16, Lucas 4-T +0.09, Elite Four Aaron 2-1 +0.04 | L78 by Champion | - |

## Candice

### cost-Candice-001: before Ace Trainer Brenna 1 (Piplup, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 52 | Deep Sea Scale | Metal Claw, Whirlpool, Fury Attack, Tackle | 112 | 1 | 110 | Elite Four Aaron 2-1 +0.20, Elite Four Bertha 1-1 +0.18, Elite Four Aaron 2-2 +0.13 | L78 by Champion | - |
| Paras | 54 | Yache Berry | Knock Off, Spore, Aromatherapy, X-Scissor | 40 | 0 | 40 | Elite Four Bertha 1-3 +0.12, Elite Four Bertha 1-4 +0.11, Gym Leader Volkner 1 +0.06 | Parasect (Volkner), L78 by Champion | - |
| Lanturn | 54 | Scope Lens | Icy Wind, Aqua Ring, Hydro Pump, Charge | 44 | 0 | 44 | Galactic Boss Cyrus 3 +0.07, Elite Four Flint 1-3 +0.06, Gym Leader Volkner 1 +0.05 | L78 by Champion | - |

### cost-Candice-002: before Skier Lexie 1 (Piplup, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 48 | - | Aqua Jet, Flash Cannon, Bubble, Yawn | 140 | 26 | 114 | Elite Four Bertha 1-2 +0.24, Elite Four Aaron 2-3 +0.24, Elite Four Aaron 2-1 +0.18 | L78 by Champion | - |
| Lapras | 48 | Black Sludge | Drill Run, Future Sight, Growl, Avalanche | 17 | 0 | 17 | Elite Four Flint 1-1 +0.05, Galactic Boss Cyrus 2 +0.04, Elite Four Bertha 1-4 +0.03 | L78 by Champion | - |
| Chatot | 50 | Mental Herb | Hyper Voice, Hidden Power, Endure, Agility | 29 | 0 | 29 | Elite Four Aaron 2-2 +0.26, Elite Four Aaron 2-3 +0.16, Elite Four Lucian 1-2 +0.11 | L78 by Champion | - |
| Roserade | 51 | Mystic Water | Poison Sting, Mega Drain, Magical Leaf, Toxic | 114 | 43 | 71 | Elite Four Bertha 1-3 +0.25, Ace Trainer Alicia 1 +0.23, Elite Four Bertha 1-1 +0.19 | L78 by Champion | - |

### cost-Candice-003: before Ace Trainer Anton 1 (Piplup, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 54 | - | Mist, Yawn, Drill Peck, Hydro Pump | 155 | 38 | 118 | Elite Four Bertha 1-2 +0.38, Barry 7-P +0.26, Elite Four Bertha 1-1 +0.24 | L78 by Champion | - |
| Illumise | 54 | - | Helping Hand, Covet, Thunder Wave, Thunder | 110 | 0 | 110 | Elite Four Lucian 1-2 +0.40, Elite Four Bertha 1-3 +0.23, Commander Jupiter 2 +0.19 | L78 by Champion | - |
| Toxicroak | 51 | Damp Rock | Sucker Punch, Toxic, Sludge Bomb, Spite | 24 | 0 | 24 | Champion Cynthia 1-4 +0.05, Champion Cynthia 1-2 +0.04, Gym Leader Volkner 1 +0.02 | L78 by Champion | - |
| Raikou | 52 | White Herb | Rain Dance, Calm Mind, Toxic, Shock Wave | 163 | 0 | 163 | Galactic Boss Cyrus 2 +0.33, Elite Four Flint 1-4 +0.29, Elite Four Aaron 2-4 +0.19 | L78 by Champion | - |

### cost-Candice-005: before Gym Leader Candice 1 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 56 | Focus Band | Whirlpool, Yawn, Drill Peck, Hydro Pump | 109 | 0 | 108 | Elite Four Bertha 1-2 +0.14, Barry 7-P +0.13, Elite Four Aaron 2-1 +0.13 | L78 by Champion | Beautifly +104 |
| Rapidash | 56 | Soft Sand | Toxic, Bounce, Flare Blitz, Stomp | 18 | 0 | 18 | Commander Mars 3 +0.08, Elite Four Lucian 1-1 +0.06, Elite Four Aaron 2-3 +0.01 | L78 by Champion | Flygon +68 |
| Beautifly | 56 | Sitrus Berry | Sleep Talk, Protect, Mega Drain, Hurricane | 41 | 0 | 41 | Elite Four Bertha 1-1 +0.16, Commander Jupiter 2 +0.15, Elite Four Bertha 1-2 +0.12 | L78 by Champion | Empoleon +104 |
| Wigglytuff | 56 | Silk Scarf | Disable, Double Slap, Hyper Voice, Perish Song | 23 | 0 | 23 | Elite Four Bertha 1-3 +0.12, Elite Four Bertha 1-4 +0.11, Barry 6-P +0.05 | L78 by Champion | Beautifly +41 |
| Flygon | 54 | Destiny Knot | Bug Buzz, Dragon Claw, Dig, Dragon Pulse | 400 | 1 | 481 | Elite Four Aaron 2-4 +0.56, Elite Four Lucian 1-2 +0.55, Elite Four Aaron 2-2 +0.44 | L78 by Champion | Rapidash +68 |

## Volkner

### cost-Volkner-001: before Galactic Boss Cyrus 2 (Chimchar, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Onix | 59 | Smooth Rock | Rock Polish, Stone Edge, Torment, Bind | 37 | 11 | 26 | Elite Four Aaron 2-2 +0.20, Elite Four Aaron 2-1 +0.17, Elite Four Aaron 2-3 +0.10 | Steelix (Champion), L78 by Champion | Cradily +11 |
| Suicune | 60 | Heat Rock | Hydro Pump, Calm Mind, Aurora Beam, Ominous Wind | 131 | 21 | 110 | Elite Four Bertha 1-1 +0.34, Elite Four Bertha 1-2 +0.32, Elite Four Flint 1-2 +0.19 | L78 by Champion | Slaking +74 |
| Shinx | 56 | Sea Incense | Wild Charge, Scary Face, Discharge, Sucker Punch | 31 | 0 | 31 | Elite Four Lucian 1-1 +0.18, Barry 7-C +0.10, Elite Four Lucian 1-2 +0.08 | Luxray (Champion), L78 by Champion | Corphish +39 |
| Corphish | 56 | Haban Berry | Protect, Dragon Dance, Superpower, Guillotine | 19 | 0 | 19 | Elite Four Lucian 1-3 +0.35, Champion Cynthia 1-3 +0.03, Champion Cynthia 1-1 +0.01 | Crawdaunt (Champion), L78 by Champion | Shinx +39 |
| Cradily | 57 | - | Recover, Spit Up, Swallow, Wring Out | 4 | 0 | 4 | Elite Four Lucian 1-2 +0.04, Elite Four Bertha 1-4 +0.03, Elite Four Bertha 1-3 +0.02 | L78 by Champion | Corphish +15 |
| Slaking | 60 | - | Amnesia, Fire Blast, Flail, Body Slam | 141 | 36 | 106 | Elite Four Flint 1-1 +0.30, Elite Four Flint 1-2 +0.16, Elite Four Lucian 1-1 +0.16 | L78 by Champion | Suicune +74 |

### cost-Volkner-002: before Gym Leader Volkner 1 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 62 | - | Aqua Jet, Yawn, Peck, Hydro Pump | 80 | 0 | 80 | Elite Four Bertha 1-1 +0.24, Elite Four Aaron 2-1 +0.21, Elite Four Aaron 2-2 +0.19 | L78 by Champion | - |
| Miltank | 62 | Smooth Rock | Gyro Ball, Heal Bell, Hammer Arm, Double-Edge | 163 | 0 | 163 | Elite Four Aaron 2-3 +0.19, Elite Four Flint 1-1 +0.18, Elite Four Bertha 1-3 +0.17 | L78 by Champion | - |
| Banette | 62 | - | Trick, Embargo, Grudge, Destiny Bond | 9 | 0 | 9 | Elite Four Lucian 1-2 +0.08, Elite Four Lucian 1-1 +0.03, Elite Four Lucian 1-3 +0.01 | L78 by Champion | - |
| Swablu | 62 | - | Mirror Move, Dragon Pulse, Perish Song, Substitute | 94 | 0 | 94 | Elite Four Aaron 2-2 +0.24, Elite Four Aaron 2-4 +0.14, Elite Four Flint 1-3 +0.13 | Altaria (Champion), L78 by Champion | - |

### cost-Volkner-003: before Gym Leader Volkner 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Torterra | 59 | Icy Rock | Mud-Slap, Synthesis, Giga Drain, Frustration | 41 | 0 | 41 | Elite Four Bertha 1-4 +0.25, Elite Four Bertha 1-1 +0.12, Elite Four Bertha 1-3 +0.07 | L78 by Champion | Pikachu +121 |
| Slaking | 62 | Light Clay | Flamethrower, Fling, Punishment, Hammer Arm | 119 | 0 | 119 | Elite Four Flint 1-1 +0.29, Elite Four Lucian 1-1 +0.16, Elite Four Aaron 2-3 +0.13 | L78 by Champion | Pikachu +71 |
| Tropius | 62 | - | Outrage, Hurricane, Solar Beam, Leaf Storm | 11 | 1 | 11 | Elite Four Bertha 1-4 +0.05, Elite Four Flint 1-3 +0.02, Barry 7-T +0.02 | L78 by Champion | Starmie +137 |
| Starmie | 62 | - | Reflect, Signal Beam, Psywave, Toxic | 314 | 0 | 314 | Elite Four Bertha 1-2 +0.59, Elite Four Bertha 1-1 +0.53, Elite Four Bertha 1-3 +0.43 | L78 by Champion | Tropius +137 |
| Pikachu | 61 | Figy Berry | Strength, Wild Charge, Light Screen, Thunder | 6 | 0 | 6 | Champion Cynthia 1-2 +0.01, Champion Cynthia 1-1 +0.01, Champion Cynthia 1-3 +0.01 | L78 by Champion | Torterra +121 |
| Infernape | 59 | - | Torment, Fire Spin, Taunt, Return | 142 | 0 | 142 | Elite Four Aaron 2-2 +0.22, Elite Four Aaron 2-3 +0.19, Elite Four Aaron 2-4 +0.14 | L78 by Champion | Torterra +88 |

### cost-Volkner-004: before Galactic Grunt 32 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shuckle | 51 | - | Sweet Scent, Power Trick, Rest, Stone Edge | 0 | 0 | 0 | Commander Mars 3 +0.00, Ace Trainer Destiny 1 +0.00, Gym Leader Volkner 1 +0.00 | L78 by Champion | - |
| Staraptor | 52 | - | Swagger, Roost, Agility, Hurricane | 230 | 2 | 228 | Elite Four Aaron 2-2 +0.42, Elite Four Aaron 2-3 +0.41, Barry 7-P +0.38 | L78 by Champion | - |
| Aggron | 56 | Wide Lens | Rollout, Dragon Pulse, Superpower, Tackle | 103 | 76 | 26 | Galactic Grunt 32 +0.31, Elite Four Aaron 2-2 +0.22, Elite Four Aaron 2-4 +0.13 | L78 by Champion | - |
| Tentacruel | 55 | Tanga Berry | Thief, Mega Drain, Frustration, Barrier | 36 | 0 | 36 | Lucas 4-T +0.09, Elite Four Bertha 1-2 +0.07, Elite Four Bertha 1-1 +0.05 | L78 by Champion | - |

## Champion

### cost-Champion-002: before Champion Cynthia 1-3 (Piplup, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Empoleon | 76 | Magnet | Whirlpool, Swords Dance, Swagger, Hydro Pump | 0 | 0 | 0 | - | - | Gligar +20 |
| Gligar | 78 | Quick Claw | Earthquake, Sky Uppercut, Swords Dance, Guillotine | 6 | 6 | 0 | Champion Cynthia 1-3 +0.00 | - | Empoleon +20 |
| Bastiodon | 78 | Power Weight | Iron Tail, Stone Edge, Earth Power, Head Smash | 2 | 2 | 0 | Champion Cynthia 1-3 +0.00 | - | Salamence +40 |
| Delibird | 78 | - | Future Sight, Avalanche, Hail, Rapid Spin | 0 | 0 | 0 | - | - | Gligar +15 |
| Lickilicky | 76 | Occa Berry | Hammer Arm, Toxic, Wring Out, Shadow Ball | 1 | 1 | 0 | Champion Cynthia 1-3 +0.00 | - | Empoleon +14 |
| Salamence | 77 | - | Double-Edge, Fly, Hydro Pump, Steel Wing | 13 | 13 | 0 | Champion Cynthia 1-3 +0.00 | - | Bastiodon +40 |

### cost-Champion-003: before Arcade Star Dahlia 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pinsir | 61 | - | Focus Energy, Rest, Sunny Day, Hyper Beam | 0 | 0 | 0 | Elite Four Bertha 1-4 +0.00, Elite Four Lucian 1-2 +0.00, Lucas 4-C +0.00 | - | - |
| Shiftry | 61 | Babiri Berry | Whirlwind, Nasty Plot, Hurricane, Giga Drain | 7 | 7 | 0 | Elite Four Bertha 1-3 +0.08, Ace Trainer Ruben 1 +0.00, Elite Four Bertha 1-1 +0.00 | - | - |
| Ampharos | 63 | Quick Powder | Brick Break, Tail Glow, Endure, Focus Punch | 0 | 0 | 0 | Elite Four Aaron 2-3 +0.00, Barry 7-T +0.00, Veteran Armando 1 +0.00 | - | - |
| Blaziken | 60 | Soft Sand | Strength, Superpower, Brave Bird, Rock Tomb | 2 | 2 | 0 | Elite Four Bertha 1-3 +0.01, Elite Four Aaron 2-3 +0.00, Barry 7-T +0.00 | - | - |

### cost-Champion-004: before Elite Four Aaron 2-4 (Turtwig, Male)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gloom | 74 | Metal Powder | Swords Dance, Sludge Bomb, Natural Gift, Petal Dance | 0 | 0 | 0 | Elite Four Bertha 1-3 +0.00 | - | - |
| Breloom | 74 | - | Sky Uppercut, Counter, Absorb, Spore | 0 | 0 | 0 | Elite Four Bertha 1-2 +0.00, Elite Four Bertha 1-1 +0.00, Elite Four Bertha 1-4 +0.00 | - | - |

### cost-Champion-005: before Psychic Brittney 1 (Turtwig, Female)

| Pokemon | Level | Item | Moves | Worth | This split | Later | Matters most in | Becomes | Best partner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Torterra | 67 | Never-Melt Ice | Crunch, Mega Drain, Giga Drain, Substitute | 2 | 2 | 0 | Elite Four Bertha 1-3 +0.01, Elite Four Bertha 1-2 +0.00, Elite Four Bertha 1-4 +0.00 | - | - |
| Cacturne | 65 | Choice Specs | Cotton Spore, Attract, Sandstorm, Destiny Bond | 1 | 1 | 0 | Elite Four Bertha 1-1 +0.01, Elite Four Aaron 2-2 +0.00, Elite Four Bertha 1-3 +0.00 | - | - |
| Prinplup | 68 | - | Scald, Metal Claw, Cut, Hydro Pump | 3 | 3 | 0 | Elite Four Bertha 1-1 +0.02, Elite Four Bertha 1-2 +0.00, Elite Four Bertha 1-4 +0.00 | - | - |
| Primeape | 66 | Adamant Orb | Fire Punch, Karate Chop, Rock Slide, Close Combat | 3 | 3 | 0 | Veteran Armando 1 +0.00, Psychic Brittney 1 +0.00, Elite Four Bertha 1-4 +0.00 | - | - |
