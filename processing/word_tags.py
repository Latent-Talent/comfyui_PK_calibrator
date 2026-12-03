"""Shared whole-word filtering and document-frequency autocomplete."""
from collections import Counter
import heapq
from .pipeline import words

MAX_TAGS = 50
MAX_TAG_LENGTH = 128
MAX_TAG_SUGGESTIONS = 30


def word_tag_configuration(data):
    raw=data.get("word_tags",[])
    if not isinstance(raw,list) or len(raw)>MAX_TAGS:
        raise ValueError("Use at most 50 word tags.")
    tags=[]
    seen=set()
    for tag in raw:
        if not isinstance(tag,dict):
            raise ValueError("Invalid word tag.")
        word=tag.get("word")
        polarity=tag.get("polarity")
        if not isinstance(word,str) or not 1<=len(word)<=MAX_TAG_LENGTH:
            raise ValueError("Word tags must contain one word of at most 128 characters.")
        word=word.strip().casefold()
        if len(word)>MAX_TAG_LENGTH or not word or words(word)!=[word] or polarity not in ("include","exclude"):
            raise ValueError("Word tags must contain one complete word and a valid include/exclude setting.")
        if word in seen:
            raise ValueError("A word may appear only once in the tag selection.")
        seen.add(word)
        tags.append(dict(word=word,polarity=polarity))
    return tags


class WordTags:
    """Count memberships in the upstream eligible pool, then test polarity.

    None disables frequency collection without disabling filtering.
    An empty search counts selected words but returns no suggestions.
    """
    def __init__(self,data,query=None):
        self.tags=word_tag_configuration(data)
        self.required={tag["word"] for tag in self.tags if tag["polarity"]=="include"}
        self.excluded={tag["word"] for tag in self.tags if tag["polarity"]=="exclude"}
        self.chosen=self.required|self.excluded
        if query is not None:
            if not isinstance(query,str) or len(query)>MAX_TAG_LENGTH:
                raise ValueError("Invalid word search.")
            query=query.strip().casefold()
        self.query=query
        self.frequency=Counter()
        self.base=0
        self.matched=0

    def accept(self,text):
        self.base+=1
        if self.tags or self.query:
            tokens=set(words(text))
            if self.query is not None:
                if self.query:
                    self.frequency.update(word for word in tokens if word in self.chosen or
                                          (len(word)<=MAX_TAG_LENGTH and self.query in word))
                else:
                    self.frequency.update(tokens & self.chosen)
            if not self.required.issubset(tokens) or not self.excluded.isdisjoint(tokens):
                return False
        self.matched+=1
        return True

    def search_result(self):
        candidates=(word for word in self.frequency if self.query and self.query in word and word not in self.chosen)
        best=heapq.nsmallest(MAX_TAG_SUGGESTIONS,candidates,
                            key=lambda word:(not word.startswith(self.query),-self.frequency[word],word))
        return {"query":self.query or "","base":self.base,"matched":self.matched,
                "suggestions":[{"word":word,"count":self.frequency[word]} for word in best],
                "counts":{word:self.frequency[word] for word in sorted(self.chosen)}}
