"""Durable rewrite plans and per-prompt transactions in the prompt library."""
import json
from .prompt_library import validate_name,dump

ACTIVE=("queued","running","saving")
RESUMABLE=("paused","partial","error")
FINISHED=("complete","finalized")


class RewriteStore:
    def __init__(self,library):
        self.lib=library

    def recover(self):
        """Called once on server startup, before any local rewrite can run."""
        with self.lib.connect() as db:
            db.execute("UPDATE rewrite_jobs SET status='paused',message='Server restarted; saved prompts are intact.',updated_at=CURRENT_TIMESTAMP WHERE status IN ('queued','running','saving')")

    def create(self,ident,name,rows,cfg,report,sources):
        validate_name(name)
        if not 1<=len(rows)<=50000: raise ValueError("Invalid rewrite input count.")
        self.lib.migrate()
        metadata=dict(report,llm=cfg,input_sets=sources,rewrite_job_id=ident)
        with self.lib.connect() as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM datasets WHERE name=?",(name,)).fetchone():
                raise ValueError("Output set already exists. Resume its rewrite or choose a new name.")
            ds=db.execute("INSERT INTO datasets(name,kind,metadata) VALUES(?,'processed',?)",(name,dump(metadata))).lastrowid
            db.execute("INSERT INTO rewrite_jobs(id,dataset_id,status,config,report,total,message) VALUES(?,?,'queued',?,?,?,?)",
                       (ident,ds,dump(cfg),dump(metadata),len(rows),"Waiting for GPU worker."))
            db.executemany("INSERT INTO rewrite_items(job_id,ordinal,original) VALUES(?,?,?)",
                           ((ident,i,dump(row)) for i,row in enumerate(rows)))

    def _job(self,db,ident):
        row=db.execute("""SELECT j.*,d.name FROM rewrite_jobs j JOIN datasets d ON d.id=j.dataset_id
                           WHERE j.id=?""",(ident,)).fetchone()
        if not row: raise ValueError("Rewrite job no longer exists.")
        return row

    def _counts(self,db,ident):
        groups={r["status"]:(r["n"],r["changed"]) for r in db.execute(
            "SELECT status,count(*) AS n,coalesce(sum(changed),0) AS changed FROM rewrite_items WHERE job_id=? GROUP BY status",(ident,))}
        success,changed=groups.get("success",(0,0))
        fallback=groups.get("fallback",(0,0))[0]
        failed=groups.get("failed",(0,0))[0]
        return dict(done=success,changed=changed,saved_count=success+fallback,
                    failed=failed+fallback,kept=fallback,pending=groups.get("pending",(0,0))[0])

    def list(self):
        with self.lib.connect() as db:
            result=[]
            for job in db.execute("""SELECT j.id,j.status,j.total,j.message,j.updated_at,d.name
                          FROM rewrite_jobs j JOIN datasets d ON d.id=j.dataset_id
                          WHERE j.status NOT IN ('complete','finalized') ORDER BY j.updated_at DESC,d.name"""):
                failed_indices=[r[0]+1 for r in db.execute("SELECT ordinal FROM rewrite_items WHERE job_id=? AND status IN ('failed','fallback') ORDER BY ordinal LIMIT 20",(job["id"],))]
                result.append(dict(job,failed_indices=failed_indices,**self._counts(db,job["id"])))
            return result

    def claim(self,ident):
        """Atomically reserve a paused job; load remaining rows in fixed input order."""
        with self.lib.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            job=self._job(db,ident)
            if job["status"] not in RESUMABLE: raise ValueError("This rewrite cannot be resumed.")
            db.execute("UPDATE rewrite_jobs SET status='queued',message='Waiting for GPU worker.',updated_at=CURRENT_TIMESTAMP WHERE id=?",(ident,))

    def plan(self,ident):
        with self.lib.connect() as db:
            job=self._job(db,ident)
            cfg=json.loads(job["config"])
            rows=[(r["ordinal"],json.loads(r["original"]),r["attempts"],r["status"])
                  for r in db.execute("SELECT ordinal,original,attempts,status FROM rewrite_items WHERE job_id=? AND status!='success' ORDER BY ordinal",(ident,))]
            history=[r[0] for r in db.execute("""SELECT p.text FROM rewrite_items i
                    JOIN memberships m ON m.dataset_id=? AND m.ordinal=i.ordinal JOIN prompts p ON p.id=m.prompt_id
                    WHERE i.job_id=? AND i.status='success' ORDER BY i.completion_sequence DESC LIMIT ?""",
                    (job["dataset_id"],ident,cfg["previous_count"]))]
            return dict(name=job["name"],cfg=cfg,report=json.loads(job["report"]),rows=rows,
                        recent=list(reversed(history)),total=job["total"],counts=self._counts(db,ident))

    def transition(self,ident,status,message):
        with self.lib.connect() as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            job=self._job(db,ident)
            if job["status"] in FINISHED: return
            db.execute("UPDATE rewrite_jobs SET status=?,message=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                       (status,message,ident))
            counts=self._counts(db,ident)
            metadata=dict(json.loads(job["report"]),rewrite_status=status,rewrite_count=counts["saved_count"],
                          rewrite_changed=counts["changed"],rewrite_failed=counts["failed"],rewrite_total=job["total"])
            db.execute("UPDATE datasets SET metadata=? WHERE id=?",(dump(metadata),job["dataset_id"]))

    def record(self,ident,index,outcome,attempts,row=None,error=None):
        """Commit membership + completion marker together; never replace a success."""
        if outcome not in ("success","failed","fallback"): raise ValueError("Invalid rewrite outcome.")
        if (outcome=="failed") != (row is None): raise ValueError("Invalid rewrite result.")
        with self.lib.connect() as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            job=self._job(db,ident)
            if job["status"]!="running": raise ValueError("Rewrite job is not running.")
            item=db.execute("SELECT status FROM rewrite_items WHERE job_id=? AND ordinal=?",(ident,index)).fetchone()
            if not item or item["status"]=="success": raise ValueError("Rewrite item is already complete or missing.")
            ds=job["dataset_id"]
            old=db.execute("SELECT prompt_id FROM memberships WHERE dataset_id=? AND ordinal=?",(ds,index)).fetchone()
            if old and row is not None:
                db.execute("DELETE FROM memberships WHERE dataset_id=? AND ordinal=?",(ds,index))
            if row is not None:
                self.lib.insert_membership(db,ds,index,row)
            if old and row is not None:
                db.execute("DELETE FROM prompts WHERE id=? AND NOT EXISTS (SELECT 1 FROM memberships WHERE prompt_id=?)",(old[0],old[0]))
            # A failed retry must not remove an already committed fallback.
            if old and row is None: outcome="fallback"
            seq=job["sequence"]+1
            db.execute("UPDATE rewrite_items SET status=?,attempts=attempts+?,error=?,changed=?,completion_sequence=? WHERE job_id=? AND ordinal=?",
                       (outcome,attempts,error[:500] if error else None,int(bool(row and row.get("rewrite_changed"))),seq,ident,index))
            db.execute("UPDATE rewrite_jobs SET sequence=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(seq,ident))

    def finalize(self,ident):
        """Explicitly accept a partial dataset and close its rewrite plan."""
        with self.lib.connect() as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            job=self._job(db,ident)
            if job["status"] not in RESUMABLE: raise ValueError("Only paused or partial rewrites may be finalized.")
            counts=self._counts(db,ident)
            if not counts["saved_count"]: raise ValueError("There are no saved prompts to finalize.")
            message="Finalized with saved prompts only; remaining edits will not run."
            db.execute("UPDATE rewrite_jobs SET status='finalized',message=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(message,ident))
            metadata=dict(json.loads(job["report"]),rewrite_status="finalized",rewrite_count=counts["saved_count"],
                          rewrite_changed=counts["changed"],rewrite_failed=counts["failed"],rewrite_total=job["total"])
            db.execute("UPDATE datasets SET metadata=? WHERE id=?",(dump(metadata),job["dataset_id"]))
            return dict(name=job["name"],**counts)

    def cancel(self,ident,allow_active=True):
        """End a rewrite permanently; retain committed rows, remove an empty output."""
        with self.lib.connect() as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            job=self._job(db,ident)
            allowed=RESUMABLE+ACTIVE if allow_active else RESUMABLE
            if job["status"] not in allowed:
                raise ValueError("This rewrite cannot be cancelled.")
            counts=self._counts(db,ident)
            retained=bool(counts["saved_count"])
            if retained:
                message="Cancelled; saved prompts retained. Remaining edits will not run."
                db.execute("UPDATE rewrite_jobs SET status='finalized',message=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(message,ident))
                metadata=dict(json.loads(job["report"]),rewrite_status="finalized",rewrite_count=counts["saved_count"],
                              rewrite_changed=counts["changed"],rewrite_failed=counts["failed"],rewrite_total=job["total"])
                db.execute("UPDATE datasets SET metadata=? WHERE id=?",(dump(metadata),job["dataset_id"]))
            else:
                # Empty datasets contain no memberships. Cascades remove the
                # abandoned rewrite plan and release the name for a new job.
                db.execute("DELETE FROM datasets WHERE id=?",(job["dataset_id"],))
            return dict(name=job["name"],retained=retained,**counts)

    def counts(self,ident):
        with self.lib.connect() as db:
            return self._counts(db,ident)
