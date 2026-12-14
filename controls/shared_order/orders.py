"""Export underlying row, reward and neighbor orders after checking the frozen plan."""
from pathlib import Path
import json,sys
base=Path(__file__).resolve().parent
p=base/'fixed_neutral_order_1620_historical_prompt'
sys.path.insert(0,str(p))
import experiment as e
config,graphs=e.inputs()
plan,audit=e.build_plan(config,graphs)
assert plan==[json.loads(s) for s in (p/'plan/manifest.jsonl').read_text().splitlines()]
assert audit==e.read_json(p/'plan/order_audit.json')
orders=[]
for g in graphs:
    for policy in e.POLICIES:
        for label in e.LABELS:
            rendered,order=e.presentation(g,policy,label,config['design_seed'])
            orders.append(dict(graph_id=g['graph_id'],policy=policy,label=label,
                        order_sha256=e.digest(order),order=order))
(base/'ordering_live_20261027/physical_orders.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in orders))
print(len(orders),'graph/policy/label orders, all 1,620 planned requests verified')
