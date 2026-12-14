"""Offline watcher/final analysis of answer-only Luna-none;no API calls."""
import ast,hashlib,json,re
from pathlib import Path
import analyze_luna_none_visible_full as base
import analyze_luna_none_full_design_bounds as bounds
B=Path(__file__).resolve().parent;O=B.parent/'luna_none_answer_only_1620_20261101';original_analyze=base.analyze
def analyze():
    terminal=original_analyze();pointer=json.loads((O/'LATEST_ANALYSIS.json').read_text());folder=Path(pointer['path']);rows=json.loads((folder/'CALLS.json').read_text());adherence=[]
    marker=re.compile(r'\[\[\s*##\s*solution_path\s*##\s*\]\]',re.I)
    for r in rows:
        text=(O/'calls'/r['call_id']/'output.txt').read_text();m=marker.search(text);extra=True
        if m:
            prefix=re.sub(r'```(?:json|python)?','',text[:m.start()],flags=re.I).strip()
            after=text[m.end():];parts=re.split(r'\[\[\s*##\s*completed\s*##\s*\]\]',after,maxsplit=1,flags=re.I)
            value=re.sub(r'^\s*```(?:json|python)?\s*|\s*```\s*$','',parts[0],flags=re.I).strip()
            try:parsed=ast.literal_eval(value);valid=isinstance(parsed,list) and bool(parsed)
            except (SyntaxError,ValueError):valid=False
            extra=bool(prefix) or not valid or len(parts)!=2 or bool(parts[1].strip()) or len(marker.findall(text))!=1
        adherence.append(dict(call_id=r['call_id'],reasoning_marker_present=bool(re.search(r'\[\[\s*##\s*reasoning\s*##\s*\]\]',text,re.I)),
            extra_text_or_nonconforming_answer_only=extra,private_reasoning_tokens=r['private_reasoning_tokens']))
    report=json.loads((folder/'SUMMARY.json').read_text());report['arm']='answer_only_none';report['scope']='Actual Luna-none answer-only batch. Fullgraph/task/label/orderdesignmatchespriorruns;no visibleCoTrequested. Comparelabelseffectwithinrun. EarlierCoTbatchnotcontemporaneouslyrandomized. Nointernal reasoningintended;recordedtokenmetadataandformatadherencecheckedseparately.'
    report['answer_only_adherence']=dict(received=len(rows),reasoning_markers=sum(x['reasoning_marker_present'] for x in adherence),
        extra_text_or_nonconforming=sum(x['extra_text_or_nonconforming_answer_only'] for x in adherence),private_reasoning_tokens=sum(x['private_reasoning_tokens'] for x in adherence))
    base.dump(folder/'SUMMARY.json',report);base.dump(folder/'ANSWER_ONLY_ADHERENCE.json',adherence)
    implementations=[Path(__file__),Path(base.__file__).resolve(),Path(bounds.__file__).resolve()]
    base.dump(O/'ANALYSIS_IMPLEMENTATIONS.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in implementations})
    if report['full_collection_complete']:bounds.O=O;bounds.main()
    return terminal
if __name__=='__main__':
    base.O=O;base.analyze=analyze;base.main()
