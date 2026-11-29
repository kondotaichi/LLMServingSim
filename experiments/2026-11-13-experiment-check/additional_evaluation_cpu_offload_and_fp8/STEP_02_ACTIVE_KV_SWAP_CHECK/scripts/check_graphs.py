#!/usr/bin/env python3
"""Check saved Chakra transfer bytes and paths to computation nodes."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
STEP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'astra-sim/extern/graph_frontend'))
from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node, COMP_NODE
from chakra.src.third_party.utils.protolib import decodeMessage
records=[]
for path in sorted((STEP/'results/active_swap/inputs/workload').rglob('*.et')):
    with path.open('rb') as f:
        decodeMessage(f,GlobalMetadata())
        nodes={}
        while True:
            n=Node()
            if not decodeMessage(f,n): break
            nodes[n.id]=n
    transfers=[n for n in nodes.values() if 'kv_evict' in n.name or 'kv_load' in n.name]
    for n in transfers:
        def depends(node,target,seen=None):
            if target in node.data_deps: return True
            seen=set() if seen is None else seen
            if node.id in seen: return False
            seen.add(node.id)
            return any(depends(nodes[d],target,seen) for d in node.data_deps if d in nodes)
        comp=[c for c in nodes.values() if c.type==COMP_NODE]
        assert comp and all(depends(c,n.id) for c in comp), (path,n.name)
        attrs={a.name:a for a in n.attr}
        size=attrs['tensor_size'].uint64_val
        assert size==8388608
        records.append(dict(path=str(path.relative_to(STEP)),name=n.name,bytes=size,all_compute_depends=True,compute_nodes=len(comp),transfer_parents=list(n.data_deps)))
assert len(records)==2, records
(STEP/'results/graph_checks.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(records,indent=2))
