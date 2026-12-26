"""The three steering-document readers exactly as miServer `9077b6d2` shipped them (ENH-018 049 FTASKS 6.2).

`cluster_reader.py` is `git show 9077b6d2:miserver/api/schemas/cluster.py`, `circuit_reader.py` the circuit schema
(its one import pointed at the copy beside it), and `profile_reader.py` the flat import's request model. The
`old_reader` group of miWorkbench 057's steering cases runs these and requires each to REFUSE the new documents,
so a v2 document can never be read by a deployed old miServer as something else (CROSS_CHAIN_LOG X58).
Frozen: never edit them to follow the live readers.
"""
