"""
Prescription Post-Processor for Printed Prescriptions
======================================================

Extracts entities from table-formatted printed prescriptions
that the CRF model might miss.
"""

import re
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass

from src.ner_rule_based import Entity


def make_entity(text: str, label: str, start: int = 0, end: int = 0) -> Entity:
    """
    Create an Entity object with proper constructor.
    """
    try:
        return Entity(text=text, label=label, start=start, end=end)
    except TypeError:
        try:
            return Entity(text, label, start, end)
        except TypeError:
            try:
                return Entity(text, label)
            except TypeError:
                return Entity(label=label, text=text)


def clean_dosage_entity(text: str) -> str:
    """
    Clean dosage text by removing garbage.
    """
    if not text:
        return ""
    
    # Remove trailing +
    text = re.sub(r'\s*\+\s*$', '', text).strip()
    
    # Remove row number patterns
    text = re.sub(r'\d+\s*days?\s*[)]', '', text, flags=re.IGNORECASE).strip()
    
    # Remove standalone row numbers
    text = re.sub(r'^\d+[)]$', '', text).strip()
    
    # Remove weight indicators
    if "kg" in text.lower() or "weight" in text.lower():
        return ""
    
    # Remove garbage suffixes
    text = re.sub(r'/\d+$', '', text).strip()
    text = re.sub(r'\s+[A-Za-z]+$', '', text).strip()
    
    # Ensure dosage has unit - but only if it's just a number
    if re.match(r'^\d+$', text):
        # If it's just a number, add "mg" as default
        text = text + " mg"
    
    return text


def is_garbage_dosage(text: str) -> bool:
    """Check if dosage is garbage."""
    if not text:
        return True
    
    text_lower = text.lower()
    
    # Skip if contains "days" (it's duration)
    if "days" in text_lower or "day" in text_lower:
        return True
    
    # Skip if it's a quantity word
    quantity_words = ["two", "three", "four", "five", "one", "six", "seven", "eight", "nine", "ten"]
    if text_lower in quantity_words:
        return True
    
    # Skip if it has row number pattern
    if re.search(r'\d+\s*days?\s*[)]', text_lower):
        return True
    
    # Skip if it's just a number without unit (keep if it has mg, etc.)
    if re.match(r'^\d+$', text_lower):
        return True
    
    # Skip weight
    if "kg" in text_lower:
        return True
    
    # Skip if it's just "mg" without a number
    if text_lower == "mg":
        return True
    
    return False


def clean_medication_name(text: str) -> str:
    """
    Clean medication name by removing prefixes ONLY.
    Does NOT remove valid drug names.
    """
    if not text:
        return ""
    
    # Remove common prefixes (TAB., CAP., etc.)
    text = re.sub(r'^(Tab|TAB|Cap|CAP|Syp|SYP|Inj|INJ|Tablet|Capsule|tablet|capsule|TAB\.|CAP\.)\s*', '', text)
    
    # Remove trailing numbers that look like quantities
    text = re.sub(r'\s+\d+\s*(?:tablets?|capsules?|tab|cap)?$', '', text, flags=re.IGNORECASE)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def extract_frequency_from_pattern(text: str) -> str:
    """
    Extract frequency from patterns like "Morning 0-0-1 Night".
    """
    if not text:
        return ""
    
    text = text.strip()
    
    # Pattern: "Morning 0-0-1 Night" or "Morning 0 - 0 - 1 Night"
    match = re.search(r'(Morning)?\s*(\d+)\s*[-]\s*(\d+)\s*[-]\s*(\d+)\s*(Night)?', text, re.IGNORECASE)
    if match:
        parts = [match.group(2), match.group(3), match.group(4)]
        freq_parts = []
        if parts[0] != '0':
            freq_parts.append('Morning')
        if parts[1] != '0':
            freq_parts.append('Afternoon')
        if parts[2] != '0':
            freq_parts.append('Night')
        if freq_parts:
            return ', '.join(freq_parts)
    
    # Check for simple pattern like "1-1-1" or "1-0-1"
    if re.match(r'^\d+-\d+-\d+$', text):
        parts = text.split('-')
        freq_parts = []
        if parts[0] != '0':
            freq_parts.append('Morning')
        if parts[1] != '0':
            freq_parts.append('Afternoon')
        if parts[2] != '0':
            freq_parts.append('Night')
        if freq_parts:
            return ', '.join(freq_parts)
    
    # Check for text-based frequencies
    if 'twice daily' in text.lower():
        return 'Twice daily'
    if 'once daily' in text.lower():
        return 'Once daily'
    if 'three times daily' in text.lower():
        return 'Three times daily'
    
    return text


def parse_table_row(cells: List[str]) -> Dict[str, str]:
    """
    Parse a single table row into structured data.
    """
    row = {}
    
    # Clean all cells
    cells = [re.sub(r'\s+', ' ', c).strip() for c in cells]
    cells = [c for c in cells if c]
    
    if len(cells) < 2:
        return row
    
    # Try to identify each cell's role
    for i, cell in enumerate(cells):
        cell_lower = cell.lower()
        
        # Skip headers
        if cell_lower in ['drug name', 'strength', 'instructions', 'frequency', 'medicine', 'dosage', 'duration']:
            continue
        
        # Check if it's medication (has letters, no numbers, not too long)
        if re.search(r'[A-Za-z]', cell) and not re.search(r'\d', cell):
            # Skip if it's a common garbage word
            garbage_words = ['tablets', 'capsules', 'tablet', 'capsule', 'tab', 'cap', 'syrup', 'injection']
            if cell_lower not in garbage_words:
                # Clean medication name
                clean_med = clean_medication_name(cell)
                if clean_med and len(clean_med) > 1 and 'nsaid' not in clean_med.lower():
                    row['medication'] = clean_med
        
        # Check if it's dosage (has numbers with mg, etc.)
        elif re.search(r'\d+\s*(?:mg|mcg|ml|g|iu)', cell, re.IGNORECASE):
            # Extract just the dosage with unit
            match = re.search(r'(\d+\.?\d*)\s*(mg|mcg|ml|g|iu)', cell, re.IGNORECASE)
            if match:
                row['dosage'] = f"{match.group(1)} {match.group(2).lower()}"
            else:
                row['dosage'] = cell
        
        # Check if it's frequency
        elif is_frequency_cell(cell):
            freq = extract_frequency_from_pattern(cell)
            if freq:
                row['frequency'] = freq
        
        # Check if it's duration
        elif re.search(r'\d+\s*(?:days?|weeks?|months?)', cell, re.IGNORECASE):
            match = re.search(r'(\d+)\s*(days?|weeks?|months?)', cell, re.IGNORECASE)
            if match:
                row['duration'] = f"{match.group(1)} {match.group(2)}"
        
        # Check if it's instructions
        elif any(word in cell_lower for word in ['after', 'before', 'meal', 'food', 'use', 'take', 'with']):
            if len(cell) > 3 and cell not in row.values():
                row['instructions'] = cell
    
    return row


def is_frequency_cell(text: str) -> bool:
    """Check if a cell contains frequency information."""
    if not text:
        return False
    
    text_lower = text.lower()
    
    patterns = [
        r'(?:once|twice|thrice|daily|times|every)',
        r'\d+-\d+-\d+',
        r'morning',
        r'night',
        r'afternoon',
        r'bedtime',
        r'tid|bid|qd|qid',
    ]
    
    for pattern in patterns:
        if re.search(pattern, text_lower):
            return True
    
    return False


def extract_medications_from_table(text: str) -> List[Tuple[str, str, str, str]]:
    """
    Extract medications from table format.
    """
    results = []
    lines = text.split('\n')
    
    # Find pipe-separated table lines
    pipe_lines = []
    for line in lines:
        if '|' in line and '---' not in line:
            pipe_lines.append(line)
    
    if not pipe_lines:
        return results
    
    # Find header row to determine column mapping
    header_row = None
    header_idx = 0
    for i, line in enumerate(pipe_lines):
        if any(h in line.lower() for h in ['drug name', 'medicine', 'strength', 'instructions', 'frequency']):
            header_row = line
            header_idx = i + 1
            break
    
    # Parse each data row
    for line in pipe_lines[header_idx:]:
        # Split by pipe
        cells = [c.strip() for c in line.split('|')]
        cells = [c for c in cells if c]
        
        if len(cells) < 2:
            continue
        
        # Parse the row
        row = parse_table_row(cells)
        
        # If we have at least medication, add the row
        if row.get('medication'):
            # Skip if medication is just garbage
            garbage_meds = ['tablets', 'capsules', 'tablet', 'capsule', 'tab', 'cap', 'nsaid']
            if row['medication'].lower() in garbage_meds:
                continue
            
            # Check for duplicates
            existing = False
            for med, _, _, _ in results:
                if med.lower() == row['medication'].lower():
                    existing = True
                    break
            
            if not existing:
                results.append((
                    row.get('medication', ''),
                    row.get('dosage', ''),
                    row.get('frequency', ''),
                    row.get('duration', '')
                ))
    
    return results


def extract_table_medications_line_by_line(text: str) -> List[Tuple[str, str, str, str]]:
    """
    Extract medications from table format using line-by-line parsing (legacy).
    """
    results = []
    
    lines = text.split('\n')
    
    for line in lines:
        line = line.strip()
        
        if not line:
            continue
        
        if not any(x in line for x in ['TAB.', 'CAP.', 'SYR.', 'SYP.', 'INJ.']):
            continue
        
        clean_line = re.sub(r'[|]', ' ', line)
        clean_line = re.sub(r'\s+', ' ', clean_line).strip()
        
        match = re.search(
            r'(\d+)\)\s*'
            r'(?:TAB\.|CAP\.|SYR\.|SYP\.|INJ\.)?\s*'
            r'([A-Z]+(?:\s+[A-Z]+)?(?:\s+[A-Z]+)?(?:\s+[A-Z]+)?)\s*'
            r'((?:[^()]+?\([^)]*\)|[^()]+?)+?)\s*'
            r'(\d+\s*Days?|Weeks?|Months?)',
            clean_line,
            re.IGNORECASE
        )
        
        if not match:
            match = re.search(
                r'(\d+)\)\s*'
                r'(?:TAB\.|CAP\.|SYR\.|SYP\.|INJ\.)?\s*'
                r'([A-Z]+(?:\s+[A-Z]+)?(?:\s+[A-Z]+)?)\s*'
                r'(.+?)\s*'
                r'(\d+\s*Days?|Weeks?|Months?)',
                clean_line,
                re.IGNORECASE
            )
        
        if match:
            med = match.group(2).strip()
            info = match.group(3).strip()
            duration = match.group(4).strip()
            
            dosage, frequency = parse_dosage_frequency(info)
            
            frequency = re.sub(r'[|]', '', frequency).strip()
            frequency = re.sub(r'\s+', ' ', frequency).strip()
            
            if frequency:
                frequency = re.sub(r'^\d+\s+', '', frequency).strip()
                frequency = re.sub(r'^[\d/]+SR?\s+', '', frequency).strip()
                frequency = re.sub(r'\s+', ' ', frequency).strip()
            
            if frequency and re.match(r'^[\s,]+$', frequency):
                frequency = ""
            
            dosage = re.sub(r'\s*\+\s*$', '', dosage).strip()
            dosage = re.sub(r'\s+', ' ', dosage).strip()
            
            med_parts = med.split()
            if len(med_parts) > 1 and med_parts[-1].isdigit():
                dosage_from_med = med_parts[-1] + "MG"
                med = ' '.join(med_parts[:-1])
                if dosage_from_med and not dosage:
                    dosage = dosage_from_med
            
            if med and len(med) > 1:
                existing = False
                for existing_med, _, _, _ in results:
                    if existing_med.lower() == med.lower():
                        existing = True
                        break
                if not existing:
                    results.append((med, dosage, frequency, duration))
    
    return results


def parse_dosage_frequency(info: str) -> Tuple[str, str]:
    """
    Parse dosage and frequency from combined info string.
    """
    dosage = ""
    frequency = ""
    
    # Check if it's a dosage pattern
    dosage_pattern = re.compile(
        r'(\d+\.?\d*\s*(?:MG|MCG|ML|G|IU|MEQ|UNITS|PUFFS|SPRAY|TAB|CAP|TABLET|CAPSULE))',
        re.IGNORECASE
    )
    
    dosage_matches = dosage_pattern.findall(info)
    if dosage_matches:
        dosage = ' + '.join([d.strip() for d in dosage_matches])
        for d in dosage_matches:
            info = info.replace(d, '')
    
    frequency = re.sub(r'\s*\+\s*', '', info).strip()
    frequency = re.sub(r'\s+', ' ', frequency).strip()
    frequency = re.sub(r'[|]', '', frequency).strip()
    frequency = re.sub(r'\s+', ' ', frequency).strip()
    
    if frequency and not re.match(r'^[\s,]+$', frequency) and len(frequency) > 1:
        pass
    else:
        frequency = ""
    
    return dosage, frequency


def extract_combined_medications(text: str) -> List[Tuple[str, str]]:
    """Extract combined medications."""
    results = []
    
    text = re.sub(r'[|]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    pattern = re.compile(
        r'([A-Z]+(?:\s+[A-Z]+)?)\s*'
        r'(\d+\.?\d*\s*MG)',
        re.IGNORECASE
    )
    
    matches = pattern.findall(text)
    
    for med, dosage in matches:
        med = med.strip()
        dosage = dosage.strip()
        if dosage.upper() == "MG" or len(med) < 2:
            continue
        if (med, dosage) not in results:
            results.append((med, dosage))
    
    return results


def extract_symptoms(text: str) -> List[Tuple[str, str]]:
    """Extract symptoms from the text."""
    symptoms = []
    
    text = re.sub(r'[|]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    patterns = [
        r'Complaint:?\s*([^.\n]+)',
        r'Symptoms?:?\s*([^.\n]+)',
        r'Diagnosis:?\s*([^.\n]+)',
        r'Observations?:?\s*([^.\n]+)',
        r'\*\s*([A-Z][a-zA-Z\s]+)',
        r'(pain|nausea|anxiety|fever|cough|congestion|wheezing|headache|weakness|vomiting|diarrhea|rash|itching|jaundice)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                symptom = ' '.join(match)
            else:
                symptom = match
            symptom = symptom.strip()
            
            if symptom and len(symptom) > 2 and not symptom.startswith('|'):
                garbage_patterns = [
                    'advice', 'patient', 'rest', 'diet', 'alcohol', 'smoking', 
                    'hygiene', 'water', 'fluids', 'exercise', 'sleep', 'stress',
                    'follow', 'report', 'maintain', 'avoid', 'drink', 'eat',
                    'sample', 'prescription', 'diagnosis', 'test', 'investigation',
                    'treatment', 'medicine', 'dosage', 'duration', 'frequency',
                    'instructions', 'remarks', 'follow-up', 'date', 'signature',
                    'authorised', 'computer generated', 'document'
                ]
                if not any(g in symptom.lower() for g in garbage_patterns):
                    if ',' in symptom:
                        for s in symptom.split(','):
                            s = s.strip()
                            if s and len(s) > 2 and not any(g in s.lower() for g in garbage_patterns):
                                symptoms.append((s, ""))
                    else:
                        symptoms.append((symptom, ""))
    
    # Remove duplicates
    unique_symptoms = []
    seen = set()
    for s in symptoms:
        key = s[0].lower()
        if key not in seen and len(s[0]) > 2:
            seen.add(key)
            unique_symptoms.append(s)
    
    return unique_symptoms


def extract_diagnosis(text: str) -> List[str]:
    """Extract diagnosis from the text."""
    diagnoses = []
    
    text = re.sub(r'[|]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    pattern = re.compile(
        r'Diagnosis:?\s*([^*\n]+)',
        re.IGNORECASE
    )
    
    for match in pattern.finditer(text):
        diagnosis = match.group(1).strip()
        diagnosis = re.sub(r'\s+', ' ', diagnosis)
        diagnosis = diagnosis.replace('*', '').strip()
        if diagnosis and len(diagnosis) > 2 and not diagnosis.startswith('|'):
            garbage_patterns = ['advice', 'patient', 'rest', 'diet', 'alcohol', 'smoking', 'hygiene']
            if not any(g in diagnosis.lower() for g in garbage_patterns):
                if ',' in diagnosis:
                    for d in diagnosis.split(','):
                        d = d.strip()
                        if d and len(d) > 2:
                            diagnoses.append(d)
                else:
                    diagnoses.append(diagnosis)
    
    return diagnoses


def extract_frequencies_from_text(text: str) -> List[str]:
    """Extract frequencies from ANY text."""
    frequencies = []
    
    text = re.sub(r'[|]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    patterns = [
        r'(?:take\s+)?(twice|once|three\s+times|2\s+times|3\s+times)\s+daily\s+(?:with\s+meals|before\s+breakfast|at\s+bedtime|for\s+\d+\s+days?)',
        r'(?:take\s+)?(twice|once|three\s+times|2\s+times|3\s+times)\s+daily',
        r'once\s+daily\s+(?:with\s+meals|before\s+breakfast|at\s+bedtime)',
        r'twice\s+daily\s+(?:with\s+meals|before\s+breakfast|at\s+bedtime)',
        r'once\s+daily',
        r'twice\s+daily',
        r'three\s+times\s+daily',
        r'(\d+)\s+times?\s+daily',
        r'every\s+(\d+)\s+hours?',
        r'every\s+(\d+)\s+days?',
        r'at\s+bedtime',
        r'before\s+breakfast',
        r'after\s+meals',
        r'with\s+meals',
        r'TID|tid|BID|bid|QD|qd|QID|qid',
        r'as\s+needed',
        r'PRN|prn',
        r'every\s+4-6\s+hours',
        r'every\s+6-8\s+hours',
        r'every\s+8\s+hours',
        r'every\s+12\s+hours',
        r'every\s+24\s+hours',
        r'\d+-\d+-\d+',
        r'Morning\s*\d+-\d+-\d+\s*Night',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                if len(match) == 2:
                    freq = f"daily on days {match[0]} through {match[1]}"
                elif len(match) == 1:
                    freq = match[0]
                else:
                    freq = ' '.join(match)
            else:
                freq = match
            
            if freq and len(freq) > 1:
                freq = re.sub(r'\s+', ' ', freq).strip()
                
                if freq.lower() in ['twice', 'once', 'three', 'every']:
                    continue
                if re.match(r'^\d+$', freq):
                    continue
                if freq.lower() in ['meals', 'breakfast', 'bedtime', 'daily']:
                    continue
                
                freq = extract_frequency_from_pattern(freq)
                frequencies.append(freq)
    
    # Remove duplicates
    unique_freqs = list(set(frequencies))
    unique_freqs.sort(key=len, reverse=True)
    
    final_freqs = []
    for freq in unique_freqs:
        is_substring = False
        for other in unique_freqs:
            if freq != other and freq.lower() in other.lower():
                is_substring = True
                break
        if not is_substring:
            final_freqs.append(freq)
    
    return final_freqs


def extract_durations_from_text(text: str) -> List[str]:
    """Extract durations from ANY text."""
    durations = []
    
    text = re.sub(r'[|]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    patterns = [
        r'for\s+(\d+\s+days?)',
        r'(\d+\s+days?)',
        r'(\d+\s+weeks?)',
        r'(\d+\s+months?)',
        r'(\d+)\s*-\s*(\d+)\s*weeks?',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                if len(match) == 2:
                    duration = f"{match[0]}-{match[1]} weeks"
                else:
                    duration = ' '.join(match)
            else:
                duration = match
            
            duration = duration.strip()
            if duration and len(duration) > 1:
                if not duration.lower().startswith('for'):
                    duration = f"for {duration}"
                durations.append(duration)
    
    unique_durations = list(set(durations))
    
    final_durations = []
    for dur in unique_durations:
        clean_dur = dur.replace('for ', '').strip()
        if clean_dur in [d.replace('for ', '').strip() for d in unique_durations]:
            if dur not in final_durations and clean_dur not in final_durations:
                final_durations.append(clean_dur)
        else:
            if dur not in final_durations:
                final_durations.append(dur)
    
    return final_durations


def clean_entities(entities: List[Entity]) -> List[Entity]:
    """Clean entities by removing garbage and duplicates."""
    cleaned = []
    seen = set()
    
    for entity in entities:
        text = entity.text.strip()
        
        if not text:
            continue
        
        # ============================================================
        # MEDICATION - PASS THROUGH WITH MINIMAL CLEANING
        # ============================================================
        if entity.label == "MEDICATION":
            # Only skip if it's explicitly garbage (exact match)
            garbage_meds = ['tablets', 'capsules', 'tablet', 'capsule', 'tab', 'cap', 'nsaid', 'drug']
            if text.lower() in garbage_meds:
                continue
            
            # Skip if it's just a number or symbol
            if re.match(r'^[\d\s|]+$', text):
                continue
            
            # Clean medication name (only remove prefixes, keep the name)
            clean_text = clean_medication_name(text)
            
            # If cleaning removed everything or left just 1 char, skip
            if not clean_text or len(clean_text) <= 1:
                continue
            
            # Keep the medication - DON'T filter based on content
            key = (entity.label, clean_text.lower())
            if key not in seen:
                seen.add(key)
                cleaned.append(make_entity(clean_text, entity.label))
            continue
        
        # ============================================================
        # DOSAGE
        # ============================================================
        if entity.label == "DOSAGE":
            if is_garbage_dosage(text):
                continue
            cleaned_text = clean_dosage_entity(text)
            if cleaned_text and len(cleaned_text) > 1:
                key = (entity.label, cleaned_text.lower())
                if key not in seen:
                    seen.add(key)
                    cleaned.append(make_entity(cleaned_text, entity.label))
            continue
        
        # ============================================================
        # FREQUENCY
        # ============================================================
        if entity.label == "FREQUENCY":
            if text in ['| | |', '|||', '|', '| |']:
                continue
            if re.match(r'^[\s|]+$', text):
                continue
            if text.lower() in ['twice', 'once', 'three', 'every']:
                continue
            if re.match(r'^\d+$', text):
                continue
            if text.lower() in ['meals', 'breakfast', 'bedtime', 'daily']:
                continue
            
            # Clean frequency
            clean_text = extract_frequency_from_pattern(text)
            if clean_text and len(clean_text) > 1:
                key = (entity.label, clean_text.lower())
                if key not in seen:
                    seen.add(key)
                    cleaned.append(make_entity(clean_text, entity.label))
            continue
        
        # ============================================================
        # SYMPTOM
        # ============================================================
        if entity.label == "SYMPTOM":
            garbage_patterns = [
                'advice', 'patient', 'rest', 'diet', 'alcohol', 'smoking', 
                'hygiene', 'water', 'fluids', 'exercise', 'sleep', 'stress',
                'follow', 'report', 'maintain', 'avoid', 'drink', 'eat',
                'sample', 'prescription', 'test', 'investigation',
                'treatment', 'medicine', 'dosage', 'duration', 'frequency',
                'instructions', 'remarks', 'follow-up', 'date', 'signature',
                'authorised', 'computer generated', 'document'
            ]
            if any(g in text.lower() for g in garbage_patterns):
                continue
            if text.startswith('|') or text.endswith('|'):
                continue
            if len(text) > 100:
                continue
            key = (entity.label, text.lower())
            if key not in seen:
                seen.add(key)
                cleaned.append(entity)
            continue
        
        # ============================================================
        # OTHER
        # ============================================================
        key = (entity.label, text.lower())
        if key not in seen:
            seen.add(key)
            cleaned.append(entity)
    
    return cleaned


def post_process_printed_prescription(text: str) -> List[Entity]:
    """Main function to extract entities from printed prescription text."""
    entities = []
    
    # 1. Extract from table rows
    table_meds = extract_medications_from_table(text)
    
    for med, dosage, frequency, duration in table_meds:
        if med and len(med) > 1:
            entities.append(make_entity(med, "MEDICATION"))
        if dosage and len(dosage) > 1:
            entities.append(make_entity(dosage, "DOSAGE"))
        if frequency and len(frequency) > 1:
            entities.append(make_entity(frequency, "FREQUENCY"))
        if duration and len(duration) > 1:
            entities.append(make_entity(duration, "DURATION"))
    
    # 2. Legacy extraction
    legacy_table_meds = extract_table_medications_line_by_line(text)
    
    for med, dosage, frequency, duration in legacy_table_meds:
        if med and len(med) > 1:
            entities.append(make_entity(med, "MEDICATION"))
        if dosage and len(dosage) > 1:
            entities.append(make_entity(dosage, "DOSAGE"))
        if frequency and len(frequency) > 1:
            entities.append(make_entity(frequency, "FREQUENCY"))
        if duration and len(duration) > 1:
            entities.append(make_entity(duration, "DURATION"))
    
    # 3. Combined medications
    combined = extract_combined_medications(text)
    for med, dosage in combined:
        if med and len(med) > 1:
            entities.append(make_entity(med, "MEDICATION"))
        if dosage and len(dosage) > 1:
            entities.append(make_entity(dosage, "DOSAGE"))
    
    # 4. Symptoms
    symptoms = extract_symptoms(text)
    for symptom, duration in symptoms:
        if symptom and len(symptom) > 2:
            entities.append(make_entity(symptom, "SYMPTOM"))
            if duration:
                entities.append(make_entity(f"for {duration}", "DURATION"))
    
    # 5. Diagnosis
    diagnoses = extract_diagnosis(text)
    for diagnosis in diagnoses:
        if diagnosis and len(diagnosis) > 2:
            entities.append(make_entity(diagnosis, "SYMPTOM"))
    
    # 6. Additional durations
    durations = extract_durations_from_text(text)
    for duration in durations:
        if duration and len(duration) > 1:
            existing = False
            for entity in entities:
                if entity.label == "DURATION" and entity.text.lower() == duration.lower():
                    existing = True
                    break
            if not existing:
                entities.append(make_entity(duration, "DURATION"))
    
    # 7. Additional frequencies
    frequencies = extract_frequencies_from_text(text)
    for frequency in frequencies:
        if frequency and len(frequency) > 1:
            existing = False
            for entity in entities:
                if entity.label == "FREQUENCY" and entity.text.lower() == frequency.lower():
                    existing = True
                    break
            if not existing:
                entities.append(make_entity(frequency, "FREQUENCY"))
    
    # 8. Clean entities
    entities = clean_entities(entities)
    
    return entities


def merge_entities(existing: List[Entity], new: List[Entity]) -> List[Entity]:
    """Merge two entity lists, avoiding duplicates."""
    seen = set()
    merged = []
    
    for entity in existing:
        key = (entity.label, entity.text.lower())
        if key not in seen:
            seen.add(key)
            merged.append(entity)
    
    for entity in new:
        key = (entity.label, entity.text.lower())
        if key not in seen:
            seen.add(key)
            merged.append(entity)
    
    return merged


def is_printed_prescription(text: str) -> bool:
    """Check if text appears to be a printed prescription with table format."""
    indicators = [
        'TAB.',
        'CAP.',
        'SYR.',
        'Tot:',
        '1) TAB',
        '2) TAB',
        '3) TAB',
        '4) TAB',
        'Morning', 
        'Night', 
        'After Food',
        '|',
        'Medicine',
        'Dosage',
        'Frequency',
        'Duration',
        'Strength',
        'Instructions',
    ]
    
    text_lower = text.lower()
    for indicator in indicators:
        if indicator.lower() in text_lower:
            return True
    
    return False