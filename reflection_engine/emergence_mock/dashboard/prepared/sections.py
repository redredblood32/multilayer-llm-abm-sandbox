"""Small ordered directories give random access without decoding preceding pages."""
from .store import encode as encoded, digest as fingerprint


def indexed_pages(writer, collection, rows, *, type_id=None, view_key=None):
    """Publish linked list pages plus an offset directory for direct selection."""
    chunks, pending, size = [], [], 0
    for row in rows:
        length = len(encoded(row)) + 1
        if pending and (len(pending) == 25 or size + length > 60 * 1024):
            chunks.append(pending)
            pending, size = [], 0
        pending.append(row)
        size += length
    if pending or not chunks:
        chunks.append(pending)
    directory = []
    offset, following = len(rows), None
    for items in reversed(chunks):
        offset -= len(items)
        data = dict(collection=collection, total=len(rows), offset=offset, items=items, next=following)
        following = writer.write('page', data, type_id=type_id, view_key=view_key)
        directory.append(dict(offset=offset, count=len(items), ref=following))
    return directory[::-1]


def page_at(reader, directory, position, collection, *, type_id=None, view_key=None):
    from .store import StoreError
    entry = directory[position]
    page = reader.read(entry['ref'], 'page', type_id=type_id, view_key=view_key)
    following = directory[position + 1]['ref'] if position + 1 < len(directory) else None
    if (page['collection'] != collection or page['offset'] != entry['offset']
            or len(page['items']) != entry['count'] or page['next'] != following
            or page['total'] != directory[-1]['offset'] + directory[-1]['count']
            or page['offset'] != sum(p['count'] for p in directory[:position])):
        raise StoreError('Invalid dashboard page ordering.')
    return page['items']
