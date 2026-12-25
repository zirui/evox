"""Read-only projections of the append-only swarm forum. No model arbitration."""


def claims(posts, scope):
    # Keep statements case-sensitive: even whitespace inside a code snippet can matter.
    withdrawn = {p["retract"]: p["id"] for p in posts if "retract" in p}
    groups, roots = {}, {}
    for post in posts:
        if "retract" in post:
            continue
        number = post["id"]
        target = post.get("supports") or post.get("refutes")
        if target:
            claim = roots[target]
        else:
            key = post.get("scope"), post["text"].strip()
            claim = groups.setdefault(key, dict(text=key[1], scope=key[0], ids=[], active=[],
                                                support=set(), counter=set(), updated=0))
            roots[number] = claim
            claim["ids"].append(number)
            if number not in withdrawn:
                claim["active"].append(number)
        claim["updated"] = max(claim["updated"], withdrawn.get(number, number))
        if number not in withdrawn:
            side = "counter" if "refutes" in post else "support"
            claim[side].update(post.get("evidence", []))

    for claim in groups.values():
        claim["support"] = sorted(claim["support"])
        claim["counter"] = sorted(claim["counter"])
        claim["stale"] = claim["scope"] != scope
        if not claim["active"]:
            claim["status"] = "retracted"
        elif claim["counter"]:
            claim["status"] = "disputed"
        elif claim["support"]:
            claim["status"] = "supported"
        else:
            claim["status"] = "hypothesis"
    return sorted(groups.values(), key=lambda c: c["updated"])


def recall(state, history, args):
    posts = state["posts"]
    scope = state.get("memory_scope")
    memory = claims(posts, scope)
    view = {key: state[key] for key in ("best_trial", "best_score", "workers", "attempts")}
    view.update(scope=scope, cursor=len(posts))
    if args.disputed:
        view["claims"] = [c for c in memory if c["status"] == "disputed"]
        return view
    if args.all:
        view.update(posts=posts, trials=history, claims=memory)
        return view

    if args.since is not None:
        if not 0 <= args.since <= len(posts):
            raise ValueError("invalid post cursor")
        after = args.after_trial
        if after is None:
            after = posts[args.since - 1].get("at_trial", -1) if args.since else -1
        if not -1 <= after < len(history):
            raise ValueError("invalid trial cursor")
        recent = posts[args.since:]
        view["trials"] = history[after + 1:]
        # Include old claims changed by a new correction, even if now unsupported.
        view["claims"] = [c for c in memory if c["updated"] > args.since and
                          (c["status"] != "hypothesis" or c["ids"][0] <= args.since)]
    else:
        pending = {w["pending"] for w in state["workers"]}
        recent = [p for p in posts if p["id"] in pending or
                  (p["id"] > len(posts) - 16 and p.get("scope") == scope)]
        view["trials"] = [t for t in history if t["trial"] == state["best_trial"] or
                          (t["trial"] >= len(history) - 8 and t.get("scope") == scope)]
        view["claims"] = [c for c in memory if not c["stale"] and c["status"] != "hypothesis"][-16:]

    withdrawn = {p["retract"] for p in posts if "retract" in p}
    status = {i: c["status"] for c in memory for i in c["ids"]}
    view["posts"] = [dict(p, stale=p.get("scope") != scope, withdrawn=p["id"] in withdrawn,
                          claim_status=status.get(p.get("supports") or p.get("refutes") or p["id"]))
                     for p in recent]
    return view
