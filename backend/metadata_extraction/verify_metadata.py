# backend/metadata_extraction/verify_metadata.py
import json
import os
from typing import Dict, Any, List
#import ollama
from pathlib import Path

class MetadataVerifier:
    """Verifies and enriches extracted metadata by filling missing fields"""
    
    def __init__(self, model_name: str = "mistral"):
        self.model_name = model_name
        self.required_fields = [
            "policy_name",
            "policy_type", 
            "provider_name",
            "coverage_details",
            "exclusions",
            "claim_process",
            "contact_info"
        ]
    
    def load_metadata(self, metadata_path: str) -> Dict[str, Any]:
        """Load existing metadata JSON file"""
        with open(metadata_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_source_text(self, text_path: str) -> str:
        """Load original policy text file"""
        with open(text_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def identify_missing_fields(self, metadata: Dict[str, Any]) -> List[str]:
        """Identify fields that are empty or missing"""
        missing = []
        for field in self.required_fields:
            value = metadata.get(field, "")
            # Check if field is empty, None, or empty list/dict
            if not value or value == "" or value == [] or value == {}:
                missing.append(field)
        return missing
    
    def extract_missing_field(self, field_name: str, text: str, context: Dict[str, Any]) -> Any:
        """Use LLM to extract a specific missing field from text"""
        
        # Specific prompts for each field type
        field_prompts = {
            "policy_name": """
                Extract the EXACT policy name from this insurance document.
                Look for phrases like "Product Name:", "Policy Name:", or similar.
                Return ONLY the policy name, nothing else.
                
                Example output: "Health Add-ons" or "Activ Health Platinum"
            """,
            
            "policy_type": """
                Identify the policy type from this insurance document.
                Common types: "Health Insurance", "Life Insurance", "Add-on Cover", 
                "Base Policy", "Rider Policy", "Travel Insurance", etc.
                Return ONLY the policy type category.
            """,
            
            "provider_name": """
                Extract the insurance provider/company name from this document.
                Look for company names, "issued by", registration numbers (IRDAI), etc.
                Return the FULL official company name.
                
                Example: "Aditya Birla Health Insurance Co. Limited"
            """,
            
            "coverage_details": """
                Extract ALL coverage benefits, features, and what is covered under this policy.
                Return as a structured JSON array with objects containing:
                - benefit_name: Name of the benefit/coverage
                - description: What it covers
                - conditions: Any specific conditions (if mentioned)
                
                Focus on Section III (BENEFITS) or similar coverage sections.
            """,
            
            "exclusions": """
                Extract ALL exclusions - what is NOT covered by this policy.
                Look for sections titled "Exclusions", "What is not covered", 
                "Permanent Exclusions", etc.
                Return as JSON array of objects with:
                - exclusion_type: Category of exclusion
                - description: What is excluded
            """,
            
            "claim_process": """
                Extract the complete claim filing process and procedures.
                Include:
                - How to intimate/notify a claim
                - Required documents
                - Timelines (e.g., 30 days to submit)
                - Contact methods for claims
                - Settlement timelines
                
                Return as a structured JSON object with these sections.
            """,
            
            "contact_info": """
                Extract ALL contact information including:
                - Phone numbers (toll-free, customer care)
                - Email addresses
                - Physical addresses
                - Website URLs
                - Any specialized contacts (senior citizens, grievances, etc.)
                
                Return as a JSON object with clearly labeled fields.
            """
        }
        
        prompt = f"""
        You are verifying insurance policy metadata. A field "{field_name}" is missing or incomplete.
        
        {field_prompts.get(field_name, f"Extract information about {field_name}")}
        
        IMPORTANT: Return ONLY valid JSON. No explanations, no markdown, no backticks.
        If information is not found, return an appropriate empty value (empty string, empty array, or empty object).
        
        Document text (relevant excerpts):
        {text[:4000]}  # Limit text to avoid token limits
        
        JSON output:
        """
        
        try:
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt
            )
            
            result = response['response'].strip()
            
            # Clean up response - remove markdown code blocks if present
            if result.startswith('```'):
                result = result.split('```')[1]
                if result.startswith('json'):
                    result = result[4:]
                result = result.strip()
            
            # Try to parse as JSON for structured fields
            if field_name in ["coverage_details", "exclusions", "claim_process", "contact_info"]:
                try:
                    return json.loads(result)
                except json.JSONDecodeError:
                    print(f"Warning: Could not parse JSON for {field_name}, returning as string")
                    return result
            
            return result
            
        except Exception as e:
            print(f"Error extracting {field_name}: {e}")
            return "" if field_name not in ["coverage_details", "exclusions"] else []
    
    def verify_and_enrich(self, metadata: Dict[str, Any], source_text: str) -> Dict[str, Any]:
        """Main verification function - fills missing fields"""
        
        print("Starting metadata verification...")
        missing_fields = self.identify_missing_fields(metadata)
        
        if not missing_fields:
            print("✓ All fields present. No enrichment needed.")
            return metadata
        
        print(f"Found {len(missing_fields)} missing fields: {missing_fields}")
        
        # Enrich each missing field
        for field in missing_fields:
            print(f"\nExtracting missing field: {field}...")
            extracted_value = self.extract_missing_field(field, source_text, metadata)
            metadata[field] = extracted_value
            print(f"✓ {field} extracted")
        
        return metadata
    
    def validate_metadata(self, metadata: Dict[str, Any]) -> tuple[bool, List[str]]:
        """Validate that all required fields are now present and valid"""
        issues = []
        
        # Check all required fields exist
        for field in self.required_fields:
            if field not in metadata:
                issues.append(f"Missing field: {field}")
                continue
            
            value = metadata[field]
            
            # Validate based on field type
            if field in ["coverage_details", "exclusions"]:
                if not isinstance(value, list):
                    issues.append(f"{field} should be a list/array")
                elif len(value) == 0:
                    issues.append(f"{field} is empty")
            
            elif field == "contact_info":
                if isinstance(value, dict):
                    if not value:
                        issues.append(f"{field} is empty")
                elif isinstance(value, str):
                    if not value.strip():
                        issues.append(f"{field} is empty")
            
            else:  # String fields
                if not value or (isinstance(value, str) and not value.strip()):
                    issues.append(f"{field} is empty")
        
        is_valid = len(issues) == 0
        return is_valid, issues
    
    def save_verified_metadata(self, metadata: Dict[str, Any], output_path: str):
        """Save verified and enriched metadata"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Verified metadata saved to: {output_path}")


def verify_metadata_file(metadata_path: str, text_path: str, output_path: str = None):
    """
    Main function to verify and enrich a metadata file
    
    Args:
        metadata_path: Path to existing metadata JSON
        text_path: Path to original policy text file
        output_path: Where to save verified metadata (defaults to same as input)
    """
    if output_path is None:
        output_path = metadata_path.replace('.json', '_verified.json')
    
    verifier = MetadataVerifier()
    
    # Load data
    print("Loading files...")
    metadata = verifier.load_metadata(metadata_path)
    source_text = verifier.load_source_text(text_path)
    
    # Verify and enrich
    enriched_metadata = verifier.verify_and_enrich(metadata, source_text)
    
    # Validate
    is_valid, issues = verifier.validate_metadata(enriched_metadata)
    
    if is_valid:
        print("\n✓ Metadata validation passed!")
    else:
        print(f"\n⚠ Validation warnings:")
        for issue in issues:
            print(f"  - {issue}")
    
    # Save
    verifier.save_verified_metadata(enriched_metadata, output_path)
    
    return enriched_metadata


# Batch processing function
def verify_all_metadata(metadata_dir: str, text_dir: str, output_dir: str = None):
    """
    Verify all metadata files in a directory
    
    Args:
        metadata_dir: Directory containing metadata JSON files
        text_dir: Directory containing source text files
        output_dir: Where to save verified files (defaults to metadata_dir/verified/)
    """
    if output_dir is None:
        output_dir = os.path.join(metadata_dir, 'verified')
    
    os.makedirs(output_dir, exist_ok=True)
    
    metadata_files = list(Path(metadata_dir).glob('*.json'))
    print(f"Found {len(metadata_files)} metadata files to verify\n")
    
    for metadata_file in metadata_files:
        print(f"\n{'='*60}")
        print(f"Processing: {metadata_file.name}")
        print('='*60)
        
        # Find corresponding text file
        text_file = Path(text_dir) / metadata_file.name.replace('.json', '.txt')
        
        if not text_file.exists():
            print(f"⚠ Warning: Source text file not found: {text_file}")
            continue
        
        output_file = os.path.join(output_dir, metadata_file.name)
        
        try:
            verify_metadata_file(str(metadata_file), str(text_file), output_file)
        except Exception as e:
            print(f"✗ Error processing {metadata_file.name}: {e}")
            continue


if __name__ == "__main__":
    # Example usage
    
    # Single file verification
    metadata_path = "backend/data/metadata/policy_metadata.json"
    text_path = "backend/data/processed/policy_text.txt"
    
    verified_metadata = verify_metadata_file(metadata_path, text_path)
    
    # Or batch process all files
    # verify_all_metadata(
    #     metadata_dir="backend/data/metadata",
    #     text_dir="backend/data/processed",
    #     output_dir="backend/data/metadata/verified"
    # )