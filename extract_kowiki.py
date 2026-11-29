"""
한국어 위키백과 덤프(kowiki-*-pages-articles.xml.bz2)에서 본문 텍스트만 뽑아
일반 텍스트 파일로 저장한다. 압축을 풀지 않고 스트리밍으로 읽으므로 메모리를 거의 쓰지 않는다.

사용법:
    python extract_kowiki.py <덤프.xml.bz2> <출력.txt> [--limit 문서수]
"""
import argparse
import bz2
import re
import sys
import time
import xml.etree.ElementTree as ET

# 가장 안쪽 틀/표부터 반복 제거 (중첩 처리)
INNER_TEMPLATE = re.compile(r'\{\{[^{}]*\}\}')
INNER_TABLE = re.compile(r'\{\|(?:(?!\{\|)[\s\S])*?\|\}')
COMMENT = re.compile(r'<!--[\s\S]*?-->')
REF_BLOCK = re.compile(r'<ref[^>/]*>[\s\S]*?</ref>', re.I)
TAG_BLOCK = re.compile(
    r'<(math|code|syntaxhighlight|source|gallery|timeline|score|pre|nowiki|chem)[^>]*>[\s\S]*?</\1>',
    re.I)
ANY_TAG = re.compile(r'<[^>\n]*>')
FILE_LINK = re.compile(r'\[\[(?:파일|그림|이미지|분류|File|Image|Category|미디어|Media):[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]', re.I)
INTERLANG = re.compile(r'\[\[[a-z\-]{2,12}:[^\[\]]*\]\]')
PIPED_LINK = re.compile(r'\[\[[^\[\]|]*\|([^\[\]]*)\]\]')
PLAIN_LINK = re.compile(r'\[\[([^\[\]|]*)\]\]')
EXT_LINK_TEXT = re.compile(r'\[(?:https?:)?//\S+\s+([^\]]*)\]')
EXT_LINK_BARE = re.compile(r'\[?(?:https?:)?//\S+\]?')
QUOTES = re.compile(r"'{2,}")
HEADING = re.compile(r'^=+\s*(.*?)\s*=+\s*$', re.M)
LIST_MARK = re.compile(r'^[*#:;]+\s*', re.M)
MAGIC = re.compile(r'__[A-Z가-힣]+__')
ENTITY = re.compile(r'&(?:nbsp|amp|lt|gt|quot|ndash|mdash|#\d+);')
BLANK_LINES = re.compile(r'\n{2,}')
HANGUL = re.compile(r'[가-힣]')


def strip_nested(text, pattern, max_rounds=20):
    for _ in range(max_rounds):
        text, n = pattern.subn('', text)
        if not n:
            break
    return text


def clean_wikitext(text):
    text = COMMENT.sub('', text)
    text = REF_BLOCK.sub('', text)
    text = TAG_BLOCK.sub('', text)
    text = strip_nested(text, INNER_TEMPLATE)
    text = strip_nested(text, INNER_TABLE)
    text = ANY_TAG.sub('', text)
    text = strip_nested(text, FILE_LINK, 3)
    text = INTERLANG.sub('', text)
    text = PIPED_LINK.sub(r'\1', text)
    text = PLAIN_LINK.sub(r'\1', text)
    text = EXT_LINK_TEXT.sub(r'\1', text)
    text = EXT_LINK_BARE.sub('', text)
    text = QUOTES.sub('', text)
    text = HEADING.sub(r'\1', text)
    text = LIST_MARK.sub('', text)
    text = MAGIC.sub('', text)
    text = ENTITY.sub(' ', text)
    # 제거하고 남은 틀/표 조각 줄은 버린다
    lines = [ln.strip() for ln in text.split('\n')]
    lines = [ln for ln in lines
             if ln and not ln.startswith(('|', '!', '{', '}')) and HANGUL.search(ln)]
    return '\n'.join(lines)


def local(tag):
    return tag.rsplit('}', 1)[-1]


def iter_articles(dump_path):
    """(제목, 위키텍스트)를 차례로 내놓는다. 일반 문서(ns=0)만, 넘겨주기 문서는 제외."""
    with bz2.open(dump_path, 'rb') as f:
        context = ET.iterparse(f, events=('start', 'end'))
        _, root = next(context)
        title = ns = text = None
        redirect = False
        for event, elem in context:
            if event != 'end':
                continue
            tag = local(elem.tag)
            if tag == 'title':
                title = elem.text
            elif tag == 'ns':
                ns = elem.text
            elif tag == 'redirect':
                redirect = True
            elif tag == 'text':
                text = elem.text
            elif tag == 'page':
                if ns == '0' and not redirect and text:
                    yield title, text
                title = ns = text = None
                redirect = False
                root.clear()


def main():
    parser = argparse.ArgumentParser(description="한국어 위키백과 덤프 → 일반 텍스트")
    parser.add_argument('dump')
    parser.add_argument('output')
    parser.add_argument('--limit', type=int, default=0, help="앞에서부터 이 개수의 문서만 처리 (시험용)")
    args = parser.parse_args()

    start = time.time()
    count = chars = 0
    with open(args.output, 'w', encoding='utf-8', newline='\n') as out:
        for title, wikitext in iter_articles(args.dump):
            body = clean_wikitext(wikitext)
            if not body:
                continue
            out.write(body)
            out.write('\n')
            count += 1
            chars += len(body)
            if count % 20000 == 0:
                print(f"  문서 {count:,}개 / {chars / 1e6:,.0f}M자 / {time.time() - start:,.0f}초",
                      flush=True)
            if args.limit and count >= args.limit:
                break
    print(f"완료: 문서 {count:,}개, {chars / 1e6:,.0f}M자, {time.time() - start:,.0f}초 → {args.output}")


if __name__ == '__main__':
    sys.exit(main())
