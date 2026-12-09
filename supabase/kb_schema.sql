create extension if not exists vector with schema extensions;

create table if not exists public.kb_manifests (
    kb_id text primary key,
    active_build_id text not null,
    manifest jsonb not null,
    updated_at timestamptz not null default now()
);

create table if not exists public.kb_chunks (
    kb_id text not null,
    build_id text not null,
    ordinal integer not null,
    chunk_id text not null,
    chunk jsonb not null,
    embedding extensions.vector(1024) not null,
    primary key (kb_id, build_id, chunk_id)
);

create index if not exists kb_chunks_build_order_idx
    on public.kb_chunks (kb_id, build_id, ordinal);

create index if not exists kb_chunks_embedding_hnsw_idx
    on public.kb_chunks
    using hnsw (embedding extensions.vector_cosine_ops);

alter table public.kb_manifests enable row level security;
alter table public.kb_chunks enable row level security;

grant all on public.kb_manifests, public.kb_chunks to service_role;

create or replace function public.match_kb_chunks(
    p_kb_id text,
    p_build_id text,
    p_query_embedding extensions.vector(1024),
    p_match_count integer default 20,
    p_books text[] default null
)
returns table (
    chunk_id text,
    embedding extensions.vector(1024),
    similarity real
)
language sql
stable
set search_path = public, extensions
set hnsw.ef_search = 100
as $$
    select
        c.chunk_id,
        c.embedding,
        (1 - (c.embedding <=> p_query_embedding))::real as similarity
    from public.kb_chunks c
    where c.kb_id = p_kb_id
      and c.build_id = p_build_id
      and (
          p_books is null
          or c.chunk->>'book' = any(p_books)
      )
    order by c.embedding <=> p_query_embedding
    limit least(greatest(p_match_count, 1), 100);
$$;

create or replace function public.get_kb_vectors(
    p_kb_id text,
    p_build_id text,
    p_chunk_ids text[]
)
returns table (
    chunk_id text,
    embedding extensions.vector(1024)
)
language sql
stable
set search_path = public, extensions
as $$
    select c.chunk_id, c.embedding
    from public.kb_chunks c
    where c.kb_id = p_kb_id
      and c.build_id = p_build_id
      and c.chunk_id = any(p_chunk_ids);
$$;

revoke all on function public.match_kb_chunks(text, text, extensions.vector, integer, text[])
    from public, anon, authenticated;
grant execute on function public.match_kb_chunks(text, text, extensions.vector, integer, text[])
    to service_role;

revoke all on function public.get_kb_vectors(text, text, text[])
    from public, anon, authenticated;
grant execute on function public.get_kb_vectors(text, text, text[])
    to service_role;
