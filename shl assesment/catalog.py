import json
import math
import re
from pathlib import Path
from typing import (Dict, Iterable, List, Optional)
KEY_CODES = {'Ability & Aptitude': 'A', 'Biodata & Situational Judgment': 'B', 'Competencies': 'C', 'Development & 360': 'D', 'Assessment Exercises': 'E', 'Knowledge & Skills': 'K', 'Personality & Behavior': 'P', 'Simulations': 'S'}

class AssessmentCatalog:
    def __init__(self):
        path = Path(__file__).resolve().parent / 'data' / 'shl_product_catalog.json'
        raw_text = path.read_text(encoding='utf-8')
        raw_text = ''.join((' ' if ord(char) < 32 else char for char in raw_text))
        raw = json.loads(raw_text)
        self.items = [self._normalize(item) for item in raw if isinstance(item, dict)]
        self.items = [item for item in self.items if item['name'] if item['url']]
        self._term_counts = []
        self._document_lengths = []
        self._df = self._build_document_frequency()
        self._average_document_length = sum(self._document_lengths) / max(1, len(self._document_lengths))

    def _normalize(self, item: Dict[str, object]) -> Dict[str, str]:
        name = str(item.get('name') or '').strip()
        url = str(item.get('link') or '').strip()
        keys = item.get('keys') if isinstance(item.get('keys'), list) else []
        codes = []
        for key in keys:
            code = KEY_CODES.get(str(key))
            if code and code not in codes:
                codes.append(code)
        if 'Development Report' in name or 'Development & 360' in keys:
            codes = ['D']
        if not codes:
            codes = ['A']
        return {'name': name, 'url': url, 'test_type': ', '.join(codes), 'description': str(item.get('description') or '').strip(), 'job_levels': ' '.join((str(v) for v in item.get('job_levels', []) if v)), 'languages': ' '.join((str(v) for v in item.get('languages', []) if v)), 'duration': str(item.get('duration') or '').strip()}

    def _tokens(self, text: str) -> List[str]:
        text = text.lower().replace('365', '365').replace('g+', ' general ')
        return re.findall('[a-z0-9]+', text)

    def _document_text(self, item: Dict[str, str]) -> str:
        return ' '.join([item['name'], item['description'], item['test_type'], item['job_levels'], item['languages']])

    def _build_document_frequency(self) -> Dict[str, int]:
        df = {}
        for item in self.items:
            counts = {}
            for term in self._tokens(self._document_text(item)):
                counts[term] = counts.get(term, 0) + 1
            self._term_counts.append(counts)
            self._document_lengths.append(sum(counts.values()))
            for term in counts:
                df[term] = df.get(term, 0) + 1
        return df

    def find_name(self, name: str) -> Optional[Dict[str, str]]:
        target = re.sub('[^a-z0-9]', '', name.lower())
        for item in self.items:
            candidate = re.sub('[^a-z0-9]', '', item['name'].lower())
            if candidate == target:
                return item
        for item in self.items:
            candidate = re.sub('[^a-z0-9]', '', item['name'].lower())
            if target:
                if target in candidate or candidate in target:
                    return item

    def search(self, query: str, limit: int=10) -> List[Dict[str, str]]:
        stopwords = {'to', 'in', 'mid', 'their', 'by', 'experience', 'on', 'an', 'it', 'be', 'or', 'entry', 'are', 'candidates', 'as', 'that', 'recommendations', 'please', 'i', 'for', 'job', 'recommendation', 'we', 'of', 'who', 'role', 'a', 'what', 'should', 'looking', 'level', 'years', 'need', 'and', 'assessment', 'tests', 'is', 'at', 'they', 'with', 'my', 'this', 'use', 'test', 'hire', 'from', 'would', 'senior', 'which', 'candidate', 'hiring', 'the', 'around', 'them', 'me', 'assessments', 'our', 'recommend'}
        query_terms = list(dict.fromkeys((term for term in self._tokens(query) if term not in stopwords)))
        if not query_terms:
            return []
        total_docs = max(1, len(self.items))
        average_length = max(1.0, self._average_document_length)
        alias_targets = {'java': ['core java'], 'spring': ['spring'], 'sql': ['sql'], 'aws': ['amazon web services'], 'docker': ['docker'], 'angular': ['angular'], 'gsa': ['global skills assessment'], 'opq': ['occupational personality questionnaire opq32r'], 'personality': ['occupational personality questionnaire opq32r'], 'numerical': ['numerical reasoning', 'numerical ability', 'numerical calculation'], 'situational': ['graduate scenarios'], 'finance': ['financial accounting', 'financial and banking'], 'financial': ['financial accounting', 'financial and banking'], 'excel': ['ms excel', 'microsoft excel 365'], 'word': ['ms word', 'microsoft word 365'], 'simulation': ['simulation'], 'contact centre': ['contact center', 'customer service'], 'contact center': ['contact center', 'customer service'], 'customer service': ['customer service', 'contact center'], 'healthcare': ['hipaa', 'medical terminology'], 'hipaa': ['hipaa'], 'safety': ['dependability', 'safety', 'health and safety'], 'dependability': ['dependability', 'safety'], 'leadership': ['opq leadership', 'leadership'], 'stakeholder': ['occupational personality questionnaire', 'leadership'], 'sales': ['global skills assessment', 'opq mq sales', 'sales transformation'], 'linux': ['linux'], 'networking': ['networking', 'implementation'], 'cognitive': ['verify interactive g+', 'general ability'], 'reasoning': ['verify interactive g+', 'numerical reasoning', 'general ability']}
        active_aliases = [(concept, targets) for concept, targets in alias_targets.items() if re.search('\\b' + re.escape(concept) + '\\b', query, re.I)]
        results = []
        for index, item in enumerate(self.items):
            counts = self._term_counts[index]
            name = item['name'].lower()
            document = self._document_text(item).lower()
            length = self._document_lengths[index]
            norm = 1.2 * (0.25 + 0.75 * length / average_length)
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                document_frequency = self._df.get(term, 0)
                idf = math.log(1 + (total_docs - document_frequency + 0.5) / (document_frequency + 0.5))
                score += idf * (tf * 2.2 / (tf + norm))
                if term in name:
                    score += 1.25
            for _, targets in active_aliases:
                if any((target in name for target in targets)):
                    score += 2.5
            lowered_query = query.lower()
            if len(lowered_query) >= 4 and lowered_query in name:
                score += 5.0
            results.append((score, item))
        results.sort(key=(lambda pair: (pair[0], pair[1]['name'])), reverse=True)
        return [item for score, item in results if score > 0][:limit]



