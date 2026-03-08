# backend/metadata_extraction/generate_metadata.py

import google.generativeai as genai
import json
import os
from pathlib import Path
from dotenv import load_dotenv

# ------------------------------------
#  Load API Key
# ------------------------------------
def get_api_key():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key
    
    config_paths = [
        Path(__file__).parent.parent.parent / "config.json",
        Path(__file__).parent.parent / "config.json",
        Path("config.json")
    ]
    
    for config_file in config_paths:
        if config_file.exists():
            try:
                with open(config_file) as f:
                    config = json.load(f)
                    api_key = config.get("GEMINI_API_KEY")
                    if api_key:
                        return api_key
            except Exception as e:
                print(f"⚠️ Error reading {config_file}: {e}")
    return None

api_key = get_api_key()
if not api_key:
    print("❌ Gemini API key not found.")
    exit(1)

genai.configure(api_key=api_key)

# ------------------------------------
#  Enhanced Metadata Extraction
# ------------------------------------
def generate_metadata_from_text(txt_file_path, output_json_path="metadata.json"):
    """
    Generate comprehensive insurance policy metadata using multi-pass extraction
    """
    
    # Read input file
    try:
        with open(txt_file_path, "r", encoding="utf-8") as f:
            text_content = f.read()
        print(f"✅ Loaded text file: {txt_file_path} ({len(text_content)} characters)")
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return None
    
    # Initialize Gemini model with larger context
    model = genai.GenerativeModel(
        "gemini-2.0-flash-exp",
        generation_config={
            "temperature": 0.1,  # More deterministic
            "top_p": 0.95,
            "max_output_tokens": 8192,
        }
    )
    
    # Enhanced prompt with specific instructions
    prompt = f"""
You are an expert insurance document analyzer. Extract COMPLETE and DETAILED metadata from this health insurance policy document.

**CRITICAL RULES:**
1. Return ONLY valid JSON - no markdown, no explanations, no code blocks
2. Extract ALL information present in the document
3. Be thorough and comprehensive
4. For arrays, include ALL items found, not just examples
5. Read the ENTIRE document carefully

**Extract the following in JSON format:**

{{
  "policy_name": "Extract the exact product name (look for 'Product Name:', 'Policy Name:', or header)",
  
  "policy_type": "Specific type (e.g., 'Health Insurance Add-on', 'Base Policy', 'Rider')",
  
  "provider_name": "Full company name with registration (e.g., 'Company Name (IRDAI Reg: XXX)')",
  
  "coverage_details": [
    {{
      "benefit_name": "Name of each benefit/add-on",
      "description": "What it covers",
      "conditions": "Any conditions or limitations",
      "sub_benefits": ["List any sub-benefits"]
    }}
  ],
  
  "exclusions": [
    {{
      "category": "Type of exclusion",
      "description": "What is excluded",
      "details": "Specific exclusion details"
    }}
  ],
  
  "claim_process": {{
    "intimation": {{
      "timeline": "When to notify (e.g., within 30 days)",
      "methods": ["Phone", "Email", "Online"],
      "contact_numbers": ["List all numbers"],
      "email_addresses": ["List all emails"]
    }},
    "documents_required": ["List ALL required documents"],
    "settlement_timeline": "How long for claim settlement",
    "special_procedures": "Any special claim procedures"
  }},
  
  "contact_info": {{
    "customer_care": "Phone number",
    "toll_free": "Toll-free number",
    "email": "Email address(es)",
    "website": "Website URL",
    "address": "Full physical address",
    "grievance_contact": "Grievance officer details"
  }},
  
  "waiting_periods": [
    {{
      "type": "Type of waiting period",
      "duration": "How long",
      "conditions": "What it applies to"
    }}
  ],
  
  "sum_insured": "Coverage amount details and how it works",
  
  "premium_details": "Premium payment information, installments, grace period"
}}

**IMPORTANT SECTIONS TO CHECK:**
- Section III: BENEFITS - Extract ALL benefits listed
- Section IV: EXCLUSIONS - Extract ALL exclusions
- Section V: GENERAL TERMS & CONDITIONS - Extract claim process
- Look for contact information at the beginning and end of document
- Check for Annexure sections with detailed lists

**Document Text:**
{text_content[:30000]}

... [Document continues - analyze ALL sections] ...

{text_content[-10000:] if len(text_content) > 30000 else ""}

**Return comprehensive JSON with ALL extracted information:**
"""
    
    try:
        print("🔍 Generating comprehensive metadata with Gemini API...")
        print("⏳ This may take 10-20 seconds for thorough analysis...")
        
        response = model.generate_content(prompt)
        metadata_text = response.text.strip()
        
        # Clean up response
        if metadata_text.startswith("```json"):
            metadata_text = metadata_text[7:]
        elif metadata_text.startswith("```"):
            metadata_text = metadata_text[3:]
        if metadata_text.endswith("```"):
            metadata_text = metadata_text[:-3]
        metadata_text = metadata_text.strip()
        
        # Parse JSON
        metadata = json.loads(metadata_text)
        
        # Add source information
        metadata["source_file"] = str(Path(txt_file_path).name)
        metadata["generated_by"] = "Gemini API"
        metadata["extraction_date"] = str(Path(txt_file_path).stat().st_mtime)
        
        # Save initial metadata
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Initial metadata saved to {output_json_path}")
        
        # Validate completeness
        missing_fields = validate_metadata(metadata)
        if missing_fields:
            print(f"\n⚠️  Some fields are incomplete: {', '.join(missing_fields)}")
            print("💡 Running targeted extraction for missing fields...")
            metadata = fill_missing_fields(metadata, text_content, model)
            
            # Save enriched version
            enriched_path = output_json_path.replace('.json', '_enriched.json')
            with open(enriched_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            print(f"✅ Enriched metadata saved to {enriched_path}")
        
        return metadata
    
    except json.JSONDecodeError as e:
        print("⚠️ Could not parse JSON. Raw response:")
        print(metadata_text[:1000])
        print(f"\nError: {e}")
        return None
    
    except Exception as e:
        print(f"❌ Error generating metadata: {e}")
        return None


def validate_metadata(metadata):
    """Check which fields are incomplete"""
    missing = []
    
    if not metadata.get("coverage_details") or len(metadata["coverage_details"]) == 0:
        missing.append("coverage_details")
    
    if not metadata.get("exclusions") or len(metadata["exclusions"]) == 0:
        missing.append("exclusions")
    
    if not metadata.get("claim_process") or not isinstance(metadata["claim_process"], dict) or len(metadata["claim_process"]) == 0:
        missing.append("claim_process")
    
    if not metadata.get("contact_info") or not isinstance(metadata["contact_info"], dict) or len(metadata["contact_info"]) == 0:
        missing.append("contact_info")
    
    return missing


def fill_missing_fields(metadata, text_content, model):
    """Targeted extraction for missing fields"""
    
    field_prompts = {
        "coverage_details": f"""
Extract ALL benefits/coverages from this insurance policy.
Look for sections like "BENEFIT", "COVERAGE", "Add-on covers".

Return JSON array of ALL benefits with:
- benefit_name
- description  
- conditions
- sub_benefits (if any)

Document:
{text_content[10000:40000]}

JSON array only:
""",
        
        "exclusions": f"""
Extract ALL exclusions from this policy.
Look for "EXCLUSIONS", "What is not covered", "Permanent Exclusions".

Return JSON array of ALL exclusions with:
- category
- description
- details

Document sections about exclusions:
{text_content[20000:50000]}

JSON array only:
""",
        
        "claim_process": f"""
Extract complete claim filing process.
Look for "Claims Procedure", "Intimation of Claim", "Claim Documents".

Return JSON object with:
- intimation (timeline, methods, contacts)
- documents_required (complete list)
- settlement_timeline
- special_procedures

Relevant sections:
{text_content[30000:60000]}

JSON object only:
""",
        
        "contact_info": f"""
Extract ALL contact information.
Look throughout document for: phone, email, address, website.

Return JSON object with:
- customer_care
- toll_free
- email
- website
- address
- grievance_contact

Check beginning and end of document:
{text_content[:5000]}
...
{text_content[-5000:]}

JSON object only:
"""
    }
    
    for field, prompt in field_prompts.items():
        if field in validate_metadata(metadata):
            try:
                print(f"   Extracting {field}...")
                response = model.generate_content(prompt)
                result = response.text.strip()
                
                # Clean response
                if result.startswith("```"):
                    result = result.split("```")[1]
                    if result.startswith("json"):
                        result = result[4:]
                    result = result.strip()
                
                parsed = json.loads(result)
                metadata[field] = parsed
                print(f"   ✅ {field} extracted")
                
            except Exception as e:
                print(f"   ⚠️ Error extracting {field}: {e}")
    
    return metadata


# ------------------------------------
#  Process with Verification
# ------------------------------------
def process_policy_file(text_path, output_path, verify=True):
    """Complete pipeline with verification"""
    
    print(f"\n{'='*60}")
    print(f"Processing: {Path(text_path).name}")
    print('='*60)
    
    metadata = generate_metadata_from_text(text_path, output_path)
    
    if metadata is None:
        print("❌ Failed to generate metadata")
        return None
    
    # Optional: Run separate verification script
    if verify:
        try:
            from verify_metadata import verify_metadata_file
            
            verified_output = output_path.replace('.json', '_verified.json')
            print(f"\n🔍 Running verification...")
            
            metadata = verify_metadata_file(output_path, text_path, verified_output)
            
        except ImportError:
            print("⚠️ verify_metadata.py not found. Skipping verification.")
        except Exception as e:
            print(f"⚠️ Verification error: {e}")
    
    return metadata


# ------------------------------------
#  Main Script
# ------------------------------------
if __name__ == "__main__":
    # script_dir = Path(__file__).parent
    
    # # Paths
    # input_file = script_dir.parent / "outputs" / "clean_text" / "sample_cleaned.txt"
    # output_file = script_dir / "outputs" / "metadata" / "sample_cleaned_metadata.json"
    
    # output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # print(f"📁 Input: {input_file}")
    # print(f"📁 Output: {output_file}")
    
    # if input_file.exists():
    #     process_policy_file(str(input_file), str(output_file), verify=False)
    # else:
    #     print(f"❌ Input file not found: {input_file}")

    from pathlib import Path

    script_dir = Path(__file__).parent
    
    # Input and output folders
    input_dir = script_dir.parent / "document_parser" / "outputs" / "clean_text"
    output_dir = script_dir / "outputs" / "metadata"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Input folder: {input_dir}")
    print(f"📁 Output folder: {output_dir}")
    print("=" * 60)
    
    txt_files = list(input_dir.glob("*.txt"))
    if not txt_files:
        print("❌ No .txt files found in clean_text folder.")
    else:
        print(f"✅ Found {len(txt_files)} text files to process.\n")
        for i, input_file in enumerate(txt_files, 1):
            output_file = output_dir / f"{input_file.stem}_metadata.json"
            print(f"[{i}/{len(txt_files)}] Processing: {input_file.name}")
            process_policy_file(str(input_file), str(output_file), verify=False)
            print(f"✅ Saved metadata → {output_file}\n")

    print("🎉 All files processed successfully!")