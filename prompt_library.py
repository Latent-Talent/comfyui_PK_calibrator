"""Shared SQLite library. Original text is immutable; membership retains provenance."""
from contextlib import contextmanager
from pathlib import Path
import json
import hashlib
import os
import re
import sqlite3
import tempfile

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}\Z")
SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts(
    id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE, normalized TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memberships(
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    ordinal INTEGER NOT NULL, prompt_id INTEGER NOT NULL REFERENCES prompts(id),
    source TEXT NOT NULL, base_model TEXT NOT NULL, rating INTEGER,
    metadata TEXT NOT NULL, PRIMARY KEY(dataset_id,ordinal)
);
CREATE INDEX IF NOT EXISTS membership_prompt ON memberships(prompt_id);
CREATE INDEX IF NOT EXISTS membership_model ON memberships(base_model);
CREATE INDEX IF NOT EXISTS membership_source ON memberships(source);
CREATE INDEX IF NOT EXISTS membership_rating ON memberships(rating);
CREATE TABLE IF NOT EXISTS legacy_errors(
    name TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime INTEGER NOT NULL, error TEXT NOT NULL
);
-- Suppress re-import of retained legacy files after explicit deletion.
CREATE TABLE IF NOT EXISTS deleted_legacy(
    name TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS rewrite_jobs(
    id TEXT PRIMARY KEY,
    dataset_id INTEGER NOT NULL UNIQUE REFERENCES datasets(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    config TEXT NOT NULL,
    report TEXT NOT NULL,
    total INTEGER NOT NULL,
    sequence INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS rewrite_items(
    job_id TEXT NOT NULL REFERENCES rewrite_jobs(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    original TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    changed INTEGER NOT NULL DEFAULT 0,
    completion_sequence INTEGER,
    PRIMARY KEY(job_id,ordinal)
);
CREATE INDEX IF NOT EXISTS rewrite_items_status ON rewrite_items(job_id,status,ordinal);
CREATE INDEX IF NOT EXISTS rewrite_items_sequence ON rewrite_items(job_id,completion_sequence);

"""

def validate_name(name):
    if not isinstance(name,str) or not NAME.fullmatch(name) or name.endswith((".", " ")):
        raise ValueError("Use a set name of 1–80 letters, numbers, spaces, underscores, dots or hyphens.")
    return name

def dump(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)

class PromptLibrary:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/"library.sqlite3"

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=30)
        try:
            db.row_factory=sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA busy_timeout=30000")
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            with db:
                yield db
        finally:
            db.close()

    def insert_membership(self,db,ds,ordinal,raw):
        if isinstance(raw,str): raw={"prompt":raw}
        if not isinstance(raw,dict): raise ValueError("Invalid prompt record.")
        text=next((raw[k] for k in ("prompt","Prompt","text","caption")
                   if isinstance(raw.get(k),str)),None)
        if text is None or len(text)>32000: raise ValueError("Invalid prompt text.")
        row=dict(raw)
        row.pop("prompt",None)
        db.execute("INSERT OR IGNORE INTO prompts(text,normalized) VALUES(?,?)",
                   (text," ".join(text.casefold().split())))
        pid=db.execute("SELECT id FROM prompts WHERE text=?",(text,)).fetchone()[0]
        rating=row.get("rating_bits")
        if type(rating) is not int or not 1<=rating<=31: rating=None
        db.execute("""INSERT INTO memberships(dataset_id,ordinal,prompt_id,source,base_model,rating,metadata)
                    VALUES(?,?,?,?,?,?,?)""",
                   (ds,ordinal,pid,str(row.get("source") or "unknown"),
                    str(row.get("base_model") or ""),rating,dump(row)))

    def _insert(self,db,name,rows,kind,metadata):
        validate_name(name)
        if db.execute("SELECT 1 FROM datasets WHERE name=?",(name,)).fetchone():
            raise FileExistsError("A set with this name already exists.")
        ds=db.execute("INSERT INTO datasets(name,kind,metadata) VALUES(?,?,?)",
                      (name,kind,dump(metadata or {}))).lastrowid
        count=0
        for raw in rows:
            self.insert_membership(db,ds,count,raw)
            count+=1
            if count>50000: raise ValueError("Maximum dataset size is 50,000 prompts.")
        if not count: raise ValueError("Cannot save an empty dataset.")
        return count

    def migrate(self):
        # Legacy files are never modified. Successful imports are identified by name.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing={r[0] for r in db.execute("SELECT name FROM datasets")}
            ignored={r[0] for r in db.execute("SELECT name FROM deleted_legacy")}
            errors={r["name"]:(r["size"],r["mtime"]) for r in db.execute("SELECT * FROM legacy_errors")}
            for path in sorted(self.root.glob("*.jsonl")):
                if path.is_symlink() or not path.is_file() or path.stem in existing or path.stem in ignored: continue
                try:
                    validate_name(path.stem)
                    st=path.stat()
                except (ValueError,OSError): continue
                if errors.get(path.stem)==(st.st_size,st.st_mtime_ns): continue
                db.execute("SAVEPOINT legacy")
                try:
                    if st.st_size>64*1024*1024: raise ValueError("File exceeds 64 MiB.")
                    meta={"legacy_file":path.name}
                    report=path.with_suffix(".report.json")
                    if report.is_file() and not report.is_symlink() and report.stat().st_size<=1024*1024:
                        try: meta["report"]=json.loads(report.read_text(encoding="utf-8"))
                        except (ValueError,OSError): pass
                    with path.open(encoding="utf-8") as stream:
                        self._insert(db,path.stem,(json.loads(line) for line in stream if line.strip()),"legacy",meta)
                    db.execute("DELETE FROM legacy_errors WHERE name=?",(path.stem,))
                    db.execute("RELEASE legacy")
                except (ValueError,OSError,OverflowError) as exc:
                    db.execute("ROLLBACK TO legacy")
                    db.execute("RELEASE legacy")
                    db.execute("INSERT OR REPLACE INTO legacy_errors VALUES(?,?,?,?)",
                               (path.stem,st.st_size,st.st_mtime_ns,str(exc)[:300]))

    def exists(self,name):
        validate_name(name)
        self.migrate()
        with self.connect() as db:
            return db.execute("SELECT 1 FROM datasets WHERE name=?",(name,)).fetchone() is not None

    def publish(self,name,rows,kind="collected",metadata=None):
        self.migrate()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._insert(db,name,rows,kind,metadata)

    def info(self):
        self.migrate()
        with self.connect() as db:
            result=[]
            for row in db.execute("""SELECT d.name,count(m.ordinal) AS count,j.status AS rewrite_status,j.total AS rewrite_total
                FROM datasets d LEFT JOIN memberships m ON d.id=m.dataset_id
                LEFT JOIN rewrite_jobs j ON j.dataset_id=d.id
                GROUP BY d.id ORDER BY d.name"""):
                entry={"name":row["name"],"count":row["count"]}
                if row["rewrite_status"] is not None:
                    entry.update(rewrite_status=row["rewrite_status"],rewrite_total=row["rewrite_total"],
                                 incomplete=row["rewrite_status"] not in ("complete","finalized"))
                result.append(entry)
            return result

    @staticmethod
    def membership_identity(row):
        # Ordinals are immutable and may be sparse (especially finalized
        # rewrites). A position in a sorted/filtered list is not an identity.
        payload = [row["dataset_id"], row["ordinal"], row["membership_rowid"],
                   row["prompt_id"], row["text"], row["metadata"]]
        return {"ordinal": row["ordinal"],
                "membership_token": hashlib.sha256(dump(payload).encode("utf-8")).hexdigest()}

    def delete_membership(self,name,ordinal,membership_token):
        """Delete precisely the displayed membership, not shared prompt text."""
        validate_name(name)
        if type(ordinal) is not int or ordinal<0 or not isinstance(membership_token,str) or not re.fullmatch(r"[0-9a-f]{64}",membership_token):
            raise ValueError("Invalid membership identity. Refresh the viewer.")
        self.migrate()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ds=db.execute("""SELECT d.id,j.status FROM datasets d
                LEFT JOIN rewrite_jobs j ON j.dataset_id=d.id WHERE d.name=?""",(name,)).fetchone()
            if ds is None:
                raise ValueError("Dataset no longer exists. Refresh the viewer.")
            if ds["status"] not in (None,"complete","finalized"):
                raise ValueError("Finalize or complete the rewrite before deleting individual prompts.")
            row=db.execute("""SELECT m.dataset_id,m.ordinal,m.rowid AS membership_rowid,
                m.prompt_id,p.text,m.metadata FROM memberships m JOIN prompts p ON p.id=m.prompt_id
                WHERE m.dataset_id=? AND m.ordinal=?""",(ds["id"],ordinal)).fetchone()
            if row is None or self.membership_identity(row)["membership_token"]!=membership_token:
                raise ValueError("Prompt changed or was already deleted. Refresh the viewer.")
            db.execute("DELETE FROM memberships WHERE dataset_id=? AND ordinal=?",(ds["id"],ordinal))
            db.execute("""DELETE FROM prompts WHERE id=? AND NOT EXISTS
                (SELECT 1 FROM memberships WHERE prompt_id=?)""",(row["prompt_id"],row["prompt_id"]))
            remaining=db.execute("SELECT count(*) FROM memberships WHERE dataset_id=?",(ds["id"],)).fetchone()[0]
            # Preserve the set even when empty, and do not renumber other
            # memberships or invalidate their identities/rewrite provenance.
            return dict(deleted=True,dataset=name,remaining=remaining,
                        ordinal=ordinal,membership_token=membership_token)

    def delete(self,name):
        """Remove one set and its unreferenced prompt texts in one transaction.

        Retain legacy files and generated exports as backups/in-flight snapshots.
        A tombstone prevents old legacy files from resurrecting the deleted set.
        """
        validate_name(name)
        self.migrate()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ds=db.execute("SELECT id FROM datasets WHERE name=?",(name,)).fetchone()
            if ds is None:
                raise ValueError("Saved prompt set does not exist: "+name)
            dsid=ds[0]
            job=db.execute("SELECT status FROM rewrite_jobs WHERE dataset_id=?",(dsid,)).fetchone()
            if job and job["status"] in ("queued","running","saving"):
                raise ValueError("Pause the active rewrite before deleting its dataset.")
            # Restrict garbage collection to the prompt IDs in this set.
            db.execute("CREATE TEMP TABLE deleting_prompts(id INTEGER PRIMARY KEY)")
            db.execute("INSERT INTO deleting_prompts SELECT DISTINCT prompt_id FROM memberships WHERE dataset_id=?",(dsid,))
            removed=db.execute("DELETE FROM memberships WHERE dataset_id=?",(dsid,)).rowcount
            orphaned=db.execute("""DELETE FROM prompts WHERE id IN (SELECT id FROM deleting_prompts)
                AND NOT EXISTS (SELECT 1 FROM memberships WHERE prompt_id=prompts.id)""").rowcount
            # Foreign key cascade removes the saved rewrite plan and its items.
            db.execute("DELETE FROM datasets WHERE id=?",(dsid,))
            db.execute("INSERT OR IGNORE INTO deleted_legacy(name) VALUES(?)",(name,))
            db.execute("DELETE FROM legacy_errors WHERE name=?",(name,))
            return {"name":name,"memberships_removed":removed,"unique_prompts_removed":orphaned,
                    "unique_prompts_retained":db.execute("SELECT count(*) FROM deleting_prompts WHERE id IN (SELECT id FROM prompts)").fetchone()[0]}

    def describe(self,name):
        validate_name(name)
        self.migrate()
        with self.connect() as db:
            row=db.execute("SELECT kind,metadata FROM datasets WHERE name=?",(name,)).fetchone()
            if row is None: raise ValueError("Saved prompt set does not exist: "+name)
            return dict(kind=row["kind"],metadata=json.loads(row["metadata"]))

    def stats(self):
        self.migrate()
        with self.connect() as db:
            result={k:db.execute("SELECT count(*) FROM "+table).fetchone()[0]
                    for k,table in (("prompts","prompts"),("datasets","datasets"),("memberships","memberships"))}
            result["migration_errors"]=[dict(r) for r in db.execute("SELECT name,error FROM legacy_errors")]
            return result

    def rows(self,name,*,allow_incomplete=False):
        validate_name(name)
        self.migrate()
        with self.connect() as db:
            ds=db.execute("SELECT id FROM datasets WHERE name=?",(name,)).fetchone()
            if ds is None: raise ValueError("Saved prompt set does not exist: "+name)
            job=db.execute("SELECT status FROM rewrite_jobs WHERE dataset_id=?",(ds[0],)).fetchone()
            if job and job["status"] not in ("complete","finalized") and not allow_incomplete:
                raise ValueError("Incomplete rewrite dataset: "+name+". Resume or finalize it in Process first.")
            return [dict(json.loads(r["metadata"]),prompt=r["text"]) for r in db.execute(
                """SELECT p.text,m.metadata FROM memberships m JOIN prompts p ON m.prompt_id=p.id
                   WHERE m.dataset_id=? ORDER BY m.ordinal""",(ds[0],))]

    @contextmanager
    def review_snapshot(self,names):
        """Read one consistent snapshot, including committed incomplete sets."""
        names=sorted({validate_name(name) for name in names})
        if not 1<=len(names)<=50: raise ValueError("Select 1–50 saved sets.")
        self.migrate()
        with self.connect() as db:
            db.execute("BEGIN")
            marks=",".join("?" for _ in names)
            present={r[0] for r in db.execute("SELECT name FROM datasets WHERE name IN ("+marks+")",names)}
            missing=set(names)-present
            if missing:raise ValueError("Saved prompt set no longer exists: "+", ".join(sorted(missing)))
            yield db,names

    def review_rows(self,db,names,order="stored",*,include_membership=False):
        """Stream memberships in the requested global order without loading all into RAM."""
        from .processing.pipeline import popularity
        db.create_function("pk_review_popularity",1,lambda raw:popularity(json.loads(raw)),deterministic=True)
        db.create_function("pk_review_length",1,len,deterministic=True)
        ordering={"stored":"d.name,m.ordinal",
                  "popular":"pk_review_popularity(m.metadata) DESC,d.name,m.ordinal",
                  "shortest":"pk_review_length(p.text),d.name,m.ordinal",
                  "longest":"pk_review_length(p.text) DESC,d.name,m.ordinal"}
        if order not in ordering:raise ValueError("Invalid review sort.")
        marks=",".join("?" for _ in names)
        for r in db.execute("""SELECT p.text,m.metadata,d.name,d.kind,m.dataset_id,m.ordinal,m.rowid AS membership_rowid,m.prompt_id,j.status AS rewrite_status
            FROM memberships m JOIN prompts p ON m.prompt_id=p.id
            JOIN datasets d ON d.id=m.dataset_id
            LEFT JOIN rewrite_jobs j ON j.dataset_id=d.id
            WHERE d.name IN ("""+marks+") ORDER BY "+ordering[order],names):
            row=dict(json.loads(r["metadata"]),prompt=r["text"],input_set=r["name"],dataset_kind=r["kind"])
            if include_membership:
                yield row,dict(self.membership_identity(r),can_delete=r["rewrite_status"] in (None,"complete","finalized"))
            else:
                yield row

    def export(self,name):
        rows=self.rows(name)
        root=self.root/".exports"
        root.mkdir(exist_ok=True)
        dest=root/(name+".jsonl")
        fd,tmp=tempfile.mkstemp(prefix=".export_",dir=root)
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as stream:
                # ASCII-safe JSONL also protects consumers that use Unicode splitlines().
                for row in rows:
                    stream.write(json.dumps(row,ensure_ascii=True,separators=(",",":"),allow_nan=False)+"\n")
            os.replace(tmp,dest)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return dest
