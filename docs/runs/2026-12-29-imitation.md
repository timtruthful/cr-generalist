# The first imitation run

The first version of [0016](../adr/0016-first-version.md): the large network, from scratch, one pass over 27,429 recorded games of seven teachers. It ran 33 hours on 29 and 30 December 2026 and ended as planned, without a skipped step, a restart or a change on the way. This record was added after the run, as [0007](../adr/0007-record-the-whole-process.md) asks for one from the start.

- **Weights:** `weights-0023053.pt`, not published. PPO starts from them ([0018](../adr/0018-ppo-first-run.md)).
- **How close it came to its teachers**, on 571 games kept from training: a loss of 0.295 for each decision where acting is possible, 95% interval over the games 0.288 to 0.301. A perfect copy would have 0.128, the teachers' own uncertainty. Of that loss 0.143 is acting or waiting, 0.037 the card and 0.115 the tile. The median game has 0.280, the best tenth 0.220 or less, the worst tenth 0.364 or more.
- **In words:** where a teacher moved, the network's likeliest card or ability is the teacher's 72% of the time, its likeliest tile 39%, and within one tile 63%. Its value names the winner in 76% of the decisions.
- **Files:** [curves.csv](2026-12-29-imitation/curves.csv) over the run and [final-games.csv](2026-12-29-imitation/final-games.csv) with the last check of each game.
- **Below this line** is the record the run wrote itself.

Started 2026-12-29 13:00 UTC.

- Code: 9f65e869570b62eb55ae558bcff8ee443880769c
- crforge data: 16.635.8
- Hardware: NVIDIA GeForce GTX 1650 (4 GB), torch 2.14.1+cu126, 3 CPU threads
- Parameters: 15,674,116
- Starting weights: none, from scratch

### Setting

```json
{
  "size": "large",
  "lanes": 3,
  "length": 64,
  "accumulate": 11,
  "passes": 1,
  "learning_rate": 0.0003,
  "final_rate": 0.05,
  "warmup_steps": 500,
  "weight_decay": 0.01,
  "clip": 1.0,
  "option_weight": 1.0,
  "tile_weight": 1.0,
  "value_weight": 0.1,
  "mirror": 0.5,
  "stat_hiding": null,
  "amp": "off",
  "seed": 0,
  "ratings": "corrected",
  "check_share": 0.02,
  "check_games": 40,
  "report_every": 50,
  "check_every": 1000,
  "keep_every": 2500,
  "network": {
    "card_width": 256,
    "stat_hide_probability": 0.1,
    "unit_width": 320,
    "unit_layers": 6,
    "unit_heads": 8,
    "pair_width": 16,
    "map_channels": 96,
    "map_blocks": 4,
    "map_summary": true,
    "slot_width": 128,
    "state_width": 448,
    "memory_width": 768,
    "head_width": 256,
    "value_width": 256
  }
}
```

### Data

```json
{
  "training": {
    "games": 27429,
    "decisions": 48661324,
    "moves": 2143916,
    "decisions_with_probabilities": 48661324,
    "decks": 9371,
    "results": {
      "seat 1": 13677,
      "seat 0": 13749,
      "draw": 3
    },
    "seats_by_teacher": {
      "golemsmash-v1": 13921,
      "golemsmash-v2": 13201,
      "kylmaro": 7592,
      "mastermind-v1": 5030,
      "plan-c": 7283,
      "royalefish-v3634": 3856,
      "ss-babaaini": 3975
    },
    "most_weight": 3.0,
    "seats_at_most_weight": 8719
  },
  "checking": {
    "games": 571,
    "decisions": 1023874,
    "moves": 45646,
    "decisions_with_probabilities": 1023874,
    "decks": 240,
    "results": {
      "seat 1": 278,
      "seat 0": 293
    },
    "seats_by_teacher": {
      "golemsmash-v1": 275,
      "golemsmash-v2": 258,
      "kylmaro": 147,
      "mastermind-v1": 137,
      "plan-c": 152,
      "royalefish-v3634": 75,
      "ss-babaaini": 98
    },
    "most_weight": 3.0,
    "seats_at_most_weight": 231
  },
  "unreadable_files": 0
}
```

### Teachers

The weights come from ratings corrected by 22,400 games at normal temperature. Typical size of a correction, as chosen: 20 points per teacher, 40 per deck, 40 per teacher on a deck (0: left out).

| Deck | Teacher | Published | Corrected | Games fitted | Agreed weight | Decisions | Weight in the loss | Influence |
|---|---|---|---|---|---|---|---|---|
| bait | golemsmash-v1 | 1483 | 1549 | 516 | 0.253 | 24.9% | 0.437 | 13.4% |
| bait | golemsmash-v2 | 1476 | 1544 | 517 | 0.244 | 23.9% | 0.440 | 12.9% |
| bait | kylmaro | 1413 | 1378 | 376 | 0.077 | 15.7% | 0.212 | 4.1% |
| bait | mastermind-v1 | 1692 | 1692 | 157 | 0.680 | 7.0% | 3.000 | 25.9% |
| bait | plan-c | 1348 | 1336 | 277 | 0.058 | 11.6% | 0.214 | 3.1% |
| bait | royalefish-v3634 | 1143 | 1107 | 148 | 0.012 | 6.0% | 0.085 | 0.6% |
| bait | ss-babaaini | 1771 | 1747 | 230 | 1.000 | 10.8% | 3.000 | 39.9% |
| balloon | golemsmash-v1 | 1655 | 1550 | 891 | 0.237 | 41.4% | 0.229 | 12.8% |
| balloon | golemsmash-v2 | 1447 | 1526 | 315 | 0.201 | 14.0% | 0.576 | 10.9% |
| balloon | kylmaro | 1433 | 1483 | 283 | 0.149 | 12.7% | 0.472 | 8.1% |
| balloon | mastermind-v1 | 1719 | 1728 | 158 | 0.817 | 6.7% | 3.000 | 26.9% |
| balloon | plan-c | 1388 | 1372 | 245 | 0.069 | 10.1% | 0.274 | 3.7% |
| balloon | royalefish-v3634 | 1184 | 1185 | 138 | 0.019 | 6.1% | 0.124 | 1.0% |
| balloon | ss-babaaini | 1769 | 1758 | 196 | 1.000 | 9.1% | 3.000 | 36.6% |
| bridge-spam | golemsmash-v1 | 1664 | 1668 | 632 | 0.279 | 28.7% | 0.386 | 13.4% |
| bridge-spam | golemsmash-v2 | 1644 | 1679 | 557 | 0.301 | 25.8% | 0.464 | 14.5% |
| bridge-spam | kylmaro | 1476 | 1562 | 242 | 0.134 | 10.8% | 0.492 | 6.4% |
| bridge-spam | mastermind-v1 | 1821 | 1796 | 179 | 0.677 | 8.0% | 3.000 | 29.0% |
| bridge-spam | plan-c | 1493 | 1512 | 272 | 0.095 | 11.4% | 0.330 | 4.6% |
| bridge-spam | royalefish-v3634 | 1326 | 1348 | 161 | 0.030 | 7.0% | 0.173 | 1.5% |
| bridge-spam | ss-babaaini | 1835 | 1852 | 192 | 1.000 | 8.4% | 3.000 | 30.5% |
| electro-giant | golemsmash-v1 | 1557 | 1579 | 588 | 0.301 | 25.8% | 0.445 | 14.6% |
| electro-giant | golemsmash-v2 | 1554 | 1583 | 568 | 0.309 | 25.7% | 0.460 | 15.0% |
| electro-giant | kylmaro | 1429 | 1432 | 294 | 0.109 | 13.3% | 0.313 | 5.3% |
| electro-giant | mastermind-v1 | 1683 | 1718 | 160 | 0.791 | 7.7% | 3.000 | 29.4% |
| electro-giant | plan-c | 1419 | 1386 | 292 | 0.079 | 12.5% | 0.240 | 3.8% |
| electro-giant | royalefish-v3634 | 1246 | 1238 | 161 | 0.028 | 7.0% | 0.155 | 1.4% |
| electro-giant | ss-babaaini | 1703 | 1752 | 169 | 1.000 | 8.0% | 3.000 | 30.5% |
| elixir-golem | golemsmash-v1 | 1440 | 1576 | 527 | 0.285 | 23.1% | 0.508 | 13.9% |
| elixir-golem | golemsmash-v2 | 1459 | 1574 | 570 | 0.281 | 25.8% | 0.449 | 13.7% |
| elixir-golem | kylmaro | 1304 | 1358 | 273 | 0.063 | 11.6% | 0.223 | 3.1% |
| elixir-golem | mastermind-v1 | 1721 | 1757 | 222 | 1.000 | 10.5% | 3.000 | 37.5% |
| elixir-golem | plan-c | 1308 | 1380 | 274 | 0.073 | 11.8% | 0.255 | 3.6% |
| elixir-golem | royalefish-v3634 | 1237 | 1261 | 206 | 0.032 | 9.6% | 0.138 | 1.6% |
| elixir-golem | ss-babaaini | 1661 | 1704 | 159 | 0.691 | 7.5% | 3.000 | 26.7% |
| giant | golemsmash-v1 | 1503 | 1596 | 617 | 0.375 | 26.6% | 0.485 | 14.7% |
| giant | golemsmash-v2 | 1429 | 1575 | 427 | 0.326 | 18.3% | 0.614 | 12.8% |
| giant | kylmaro | 1357 | 1430 | 289 | 0.119 | 13.7% | 0.298 | 4.7% |
| giant | mastermind-v1 | 1792 | 1737 | 244 | 1.000 | 11.0% | 3.000 | 37.6% |
| giant | plan-c | 1372 | 1416 | 315 | 0.108 | 14.2% | 0.263 | 4.2% |
| giant | royalefish-v3634 | 1246 | 1237 | 198 | 0.031 | 8.9% | 0.120 | 1.2% |
| giant | ss-babaaini | 1716 | 1729 | 167 | 0.945 | 7.3% | 3.000 | 24.8% |
| goblin-drill | golemsmash-v1 | 1522 | 1565 | 591 | 0.224 | 27.3% | 0.370 | 12.6% |
| goblin-drill | golemsmash-v2 | 1487 | 1548 | 499 | 0.199 | 22.9% | 0.393 | 11.2% |
| goblin-drill | kylmaro | 1415 | 1390 | 335 | 0.067 | 14.6% | 0.206 | 3.8% |
| goblin-drill | mastermind-v1 | 1825 | 1781 | 283 | 1.000 | 14.0% | 3.000 | 52.6% |
| goblin-drill | plan-c | 1356 | 1334 | 261 | 0.045 | 10.8% | 0.189 | 2.6% |
| goblin-drill | royalefish-v3634 | 1126 | 1096 | 129 | 0.009 | 5.9% | 0.066 | 0.5% |
| goblin-drill | ss-babaaini | 1632 | 1724 | 105 | 0.674 | 4.5% | 3.000 | 16.8% |
| goblin-giant | golemsmash-v1 | 1536 | 1608 | 560 | 0.312 | 24.9% | 0.427 | 12.0% |
| goblin-giant | golemsmash-v2 | 1532 | 1669 | 553 | 0.477 | 24.6% | 0.661 | 18.4% |
| goblin-giant | kylmaro | 1411 | 1464 | 309 | 0.115 | 13.6% | 0.287 | 4.4% |
| goblin-giant | mastermind-v1 | 1792 | 1776 | 230 | 1.000 | 10.6% | 3.000 | 36.0% |
| goblin-giant | plan-c | 1391 | 1443 | 287 | 0.099 | 12.0% | 0.282 | 3.8% |
| goblin-giant | royalefish-v3634 | 1205 | 1284 | 168 | 0.033 | 7.1% | 0.158 | 1.3% |
| goblin-giant | ss-babaaini | 1716 | 1760 | 143 | 0.898 | 7.1% | 3.000 | 24.1% |
| golem | golemsmash-v1 | 1562 | 1662 | 485 | 0.348 | 20.2% | 0.642 | 16.5% |
| golem | golemsmash-v2 | 1626 | 1700 | 687 | 0.452 | 30.5% | 0.551 | 21.5% |
| golem | kylmaro | 1462 | 1502 | 290 | 0.114 | 13.1% | 0.325 | 5.4% |
| golem | mastermind-v1 | 1700 | 1815 | 169 | 1.000 | 7.6% | 3.000 | 28.9% |
| golem | plan-c | 1494 | 1498 | 356 | 0.112 | 15.4% | 0.270 | 5.3% |
| golem | royalefish-v3634 | 1250 | 1281 | 154 | 0.025 | 7.7% | 0.119 | 1.2% |
| golem | ss-babaaini | 1634 | 1749 | 123 | 0.633 | 5.5% | 3.000 | 21.1% |
| graveyard | golemsmash-v1 | 1475 | 1587 | 359 | 0.223 | 16.2% | 0.586 | 11.5% |
| graveyard | golemsmash-v2 | 1541 | 1621 | 506 | 0.282 | 22.8% | 0.527 | 14.5% |
| graveyard | kylmaro | 1528 | 1491 | 469 | 0.114 | 21.2% | 0.228 | 5.9% |
| graveyard | mastermind-v1 | 1699 | 1732 | 136 | 0.608 | 6.4% | 3.000 | 23.3% |
| graveyard | plan-c | 1479 | 1465 | 371 | 0.095 | 16.0% | 0.253 | 4.9% |
| graveyard | royalefish-v3634 | 1234 | 1307 | 154 | 0.032 | 6.9% | 0.197 | 1.6% |
| graveyard | ss-babaaini | 1789 | 1804 | 232 | 1.000 | 10.5% | 3.000 | 38.3% |
| hog-rider | golemsmash-v1 | 1406 | 1450 | 489 | 0.170 | 22.3% | 0.313 | 10.0% |
| hog-rider | golemsmash-v2 | 1438 | 1481 | 579 | 0.211 | 27.0% | 0.321 | 12.4% |
| hog-rider | kylmaro | 1348 | 1345 | 373 | 0.082 | 15.9% | 0.211 | 4.8% |
| hog-rider | mastermind-v1 | 1623 | 1705 | 193 | 1.000 | 9.1% | 3.000 | 38.9% |
| hog-rider | plan-c | 1304 | 1280 | 295 | 0.052 | 12.6% | 0.171 | 3.1% |
| hog-rider | royalefish-v3634 | 1069 | 1008 | 145 | 0.008 | 6.1% | 0.054 | 0.5% |
| hog-rider | ss-babaaini | 1580 | 1692 | 154 | 0.913 | 7.1% | 3.000 | 30.3% |
| lava-hound | golemsmash-v1 | 1628 | 1584 | 752 | 0.291 | 33.6% | 0.332 | 14.6% |
| lava-hound | golemsmash-v2 | 1560 | 1572 | 521 | 0.266 | 23.3% | 0.439 | 13.3% |
| lava-hound | kylmaro | 1405 | 1440 | 265 | 0.107 | 10.7% | 0.384 | 5.3% |
| lava-hound | mastermind-v1 | 1742 | 1763 | 174 | 1.000 | 8.7% | 3.000 | 33.8% |
| lava-hound | plan-c | 1398 | 1408 | 236 | 0.085 | 10.5% | 0.312 | 4.3% |
| lava-hound | royalefish-v3634 | 1174 | 1196 | 145 | 0.020 | 6.1% | 0.125 | 1.0% |
| lava-hound | ss-babaaini | 1719 | 1736 | 157 | 0.830 | 7.1% | 3.000 | 27.7% |
| mega-knight | golemsmash-v1 | 1536 | 1527 | 569 | 0.337 | 25.3% | 0.484 | 14.6% |
| mega-knight | golemsmash-v2 | 1532 | 1538 | 542 | 0.364 | 25.6% | 0.517 | 15.7% |
| mega-knight | kylmaro | 1411 | 1382 | 293 | 0.123 | 13.2% | 0.340 | 5.3% |
| mega-knight | mastermind-v1 | 1792 | 1658 | 238 | 0.837 | 10.9% | 2.805 | 36.2% |
| mega-knight | plan-c | 1391 | 1290 | 279 | 0.066 | 11.5% | 0.208 | 2.8% |
| mega-knight | royalefish-v3634 | 1205 | 1139 | 158 | 0.023 | 6.7% | 0.124 | 1.0% |
| mega-knight | ss-babaaini | 1716 | 1684 | 154 | 1.000 | 6.9% | 3.000 | 24.4% |
| miner | golemsmash-v1 | 1536 | 1355 | 568 | 0.191 | 26.3% | 0.291 | 10.3% |
| miner | golemsmash-v2 | 1532 | 1372 | 543 | 0.215 | 25.9% | 0.333 | 11.6% |
| miner | kylmaro | 1411 | 1189 | 298 | 0.060 | 12.7% | 0.190 | 3.3% |
| miner | mastermind-v1 | 1792 | 1591 | 229 | 0.977 | 10.9% | 3.000 | 44.1% |
| miner | plan-c | 1391 | 1116 | 282 | 0.036 | 11.1% | 0.131 | 2.0% |
| miner | royalefish-v3634 | 1205 | 955 | 159 | 0.012 | 6.0% | 0.079 | 0.6% |
| miner | ss-babaaini | 1716 | 1594 | 139 | 1.000 | 7.0% | 3.000 | 28.1% |
| minion-giant | golemsmash-v1 | 1605 | 1560 | 596 | 0.226 | 26.9% | 0.382 | 12.9% |
| minion-giant | golemsmash-v2 | 1621 | 1564 | 637 | 0.234 | 29.3% | 0.363 | 13.3% |
| minion-giant | kylmaro | 1439 | 1334 | 263 | 0.047 | 11.6% | 0.186 | 2.7% |
| minion-giant | mastermind-v1 | 1910 | 1774 | 275 | 1.000 | 13.4% | 3.000 | 50.2% |
| minion-giant | plan-c | 1342 | 1255 | 189 | 0.027 | 8.2% | 0.151 | 1.6% |
| minion-giant | royalefish-v3634 | 1172 | 1086 | 133 | 0.009 | 5.6% | 0.069 | 0.5% |
| minion-giant | ss-babaaini | 1742 | 1714 | 111 | 0.659 | 5.0% | 3.000 | 18.9% |
| mortar | golemsmash-v1 | 1546 | 1650 | 404 | 0.258 | 19.2% | 0.569 | 14.7% |
| mortar | golemsmash-v2 | 1590 | 1646 | 516 | 0.252 | 24.4% | 0.436 | 14.3% |
| mortar | kylmaro | 1441 | 1528 | 248 | 0.110 | 11.1% | 0.419 | 6.3% |
| mortar | mastermind-v1 | 1727 | 1778 | 154 | 0.624 | 7.2% | 3.000 | 29.1% |
| mortar | plan-c | 1607 | 1508 | 549 | 0.096 | 24.1% | 0.169 | 5.5% |
| mortar | royalefish-v3634 | 1287 | 1310 | 156 | 0.024 | 6.8% | 0.150 | 1.4% |
| mortar | ss-babaaini | 1723 | 1846 | 164 | 1.000 | 7.1% | 3.000 | 28.7% |
| royal-giant | golemsmash-v1 | 1483 | 1524 | 493 | 0.171 | 21.9% | 0.367 | 10.1% |
| royal-giant | golemsmash-v2 | 1489 | 1537 | 481 | 0.187 | 22.7% | 0.386 | 11.0% |
| royal-giant | kylmaro | 1414 | 1409 | 339 | 0.077 | 15.4% | 0.235 | 4.5% |
| royal-giant | mastermind-v1 | 1832 | 1779 | 269 | 1.000 | 12.7% | 3.000 | 48.0% |
| royal-giant | plan-c | 1415 | 1359 | 340 | 0.054 | 15.2% | 0.168 | 3.2% |
| royal-giant | royalefish-v3634 | 1141 | 1118 | 141 | 0.010 | 6.0% | 0.080 | 0.6% |
| royal-giant | ss-babaaini | 1713 | 1712 | 137 | 0.630 | 6.0% | 3.000 | 22.5% |
| royal-hogs | golemsmash-v1 | 1547 | 1469 | 566 | 0.191 | 26.3% | 0.333 | 11.2% |
| royal-hogs | golemsmash-v2 | 1560 | 1490 | 614 | 0.221 | 29.0% | 0.349 | 13.0% |
| royal-hogs | kylmaro | 1411 | 1293 | 300 | 0.056 | 12.3% | 0.210 | 3.3% |
| royal-hogs | mastermind-v1 | 1804 | 1708 | 222 | 1.000 | 10.7% | 3.000 | 41.1% |
| royal-hogs | plan-c | 1341 | 1240 | 236 | 0.039 | 8.9% | 0.202 | 2.3% |
| royal-hogs | royalefish-v3634 | 1137 | 1020 | 137 | 0.008 | 5.5% | 0.070 | 0.5% |
| royal-hogs | ss-babaaini | 1753 | 1650 | 164 | 0.672 | 7.4% | 3.000 | 28.6% |
| three-musketeers | golemsmash-v1 | 1536 | 1574 | 551 | 0.241 | 24.9% | 0.448 | 13.6% |
| three-musketeers | golemsmash-v2 | 1532 | 1581 | 543 | 0.254 | 24.6% | 0.477 | 14.3% |
| three-musketeers | kylmaro | 1411 | 1365 | 313 | 0.057 | 13.5% | 0.194 | 3.2% |
| three-musketeers | mastermind-v1 | 1792 | 1779 | 224 | 1.000 | 10.6% | 3.000 | 38.6% |
| three-musketeers | plan-c | 1391 | 1378 | 286 | 0.062 | 12.5% | 0.229 | 3.5% |
| three-musketeers | royalefish-v3634 | 1205 | 1206 | 164 | 0.019 | 6.9% | 0.126 | 1.1% |
| three-musketeers | ss-babaaini | 1716 | 1688 | 151 | 0.530 | 7.1% | 3.000 | 25.8% |
| x-bow | golemsmash-v1 | 1449 | 1490 | 542 | 0.192 | 24.2% | 0.327 | 10.7% |
| x-bow | golemsmash-v2 | 1447 | 1513 | 517 | 0.226 | 23.9% | 0.389 | 12.5% |
| x-bow | kylmaro | 1342 | 1343 | 309 | 0.069 | 14.4% | 0.198 | 3.8% |
| x-bow | mastermind-v1 | 1660 | 1728 | 168 | 1.000 | 7.8% | 3.000 | 31.8% |
| x-bow | plan-c | 1344 | 1307 | 311 | 0.054 | 14.1% | 0.158 | 3.0% |
| x-bow | royalefish-v3634 | 1107 | 1086 | 154 | 0.012 | 6.4% | 0.075 | 0.6% |
| x-bow | ss-babaaini | 1685 | 1710 | 195 | 0.882 | 9.3% | 3.000 | 37.5% |

### Log

- 2026-12-29 13:00 UTC, step 0 (0 decisions): started
- 2026-12-29 17:07 UTC, step 2,500 (5,280,000 decisions): kept weights-0002500.pt
- 2026-12-29 20:53 UTC, step 5,000 (10,560,000 decisions): kept weights-0005000.pt
- 2026-12-30 00:19 UTC, step 7,500 (15,840,000 decisions): kept weights-0007500.pt
- 2026-12-30 03:44 UTC, step 10,000 (21,120,000 decisions): kept weights-0010000.pt
- 2026-12-30 07:09 UTC, step 12,500 (26,400,000 decisions): kept weights-0012500.pt
- 2026-12-30 10:34 UTC, step 15,000 (31,680,000 decisions): kept weights-0015000.pt
- 2026-12-30 13:59 UTC, step 17,500 (36,960,000 decisions): kept weights-0017500.pt
- 2026-12-30 17:25 UTC, step 20,000 (42,240,000 decisions): kept weights-0020000.pt
- 2026-12-30 20:50 UTC, step 22,500 (47,520,000 decisions): kept weights-0022500.pt
- 2026-12-30 21:52 UTC, step 23,053 (48,661,324 decisions): kept weights-0023053.pt
- 2026-12-30 21:52 UTC, step 23,053 (48,661,324 decisions): finished; final weights weights-0023053.pt

Final numbers, on the games kept from training:

```json
{
  "steps": 23053,
  "trained_on": 48661324,
  "steps_skipped": 0,
  "decisions": 1023874.0,
  "closed": 0.0,
  "loss": 0.2945,
  "loss_floor": 0.1277,
  "act_loss": 0.1428,
  "act_floor": 0.0957,
  "act_learned": 0.5987,
  "act_rate": 0.9988,
  "p_act_on_acts": 0.2658,
  "p_act_on_waits": 0.0426,
  "act_recall": 0.1519,
  "act_precision": 0.6387,
  "option_loss": 0.6689,
  "option_floor": 0.0914,
  "option_accuracy": 0.7208,
  "tile_loss": 2.1561,
  "tile_floor": 0.5058,
  "tile_accuracy": 0.386,
  "tile_near": 0.6292,
  "value_loss": 0.6432,
  "value_accuracy": 0.7594
}
```
