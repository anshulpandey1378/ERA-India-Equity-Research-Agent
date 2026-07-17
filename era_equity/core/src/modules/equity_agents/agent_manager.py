import pandas as pd
import json
import os
from typing import Dict, Optional
from agents import Runner, RunConfig, ModelSettings  # Import from openai-agents package

# Import from local equity_agents
from .tagline_agent import tagline_agent
from .company_overview_agent import company_overview_agent
from .investment_overview_agent import investment_overview_agent
from .valuation_overview_agent import valuation_overview_agent
from .risks_agent import risks_agent
from .competitor_analysis_agent import competitor_analysis_agent
from .major_takeaways_agent import major_takeaways_agent
from .news_summary_agent import news_summary_agent

class EquityResearchAgentManager:
    """Manager class to coordinate all equity research agents."""
    
    def __init__(self):
        self.agents = {
            'tagline': tagline_agent,
            'company_overview': company_overview_agent,
            'investment_overview': investment_overview_agent, 
            'valuation_overview': valuation_overview_agent,
            'risks': risks_agent,
            'competitor_analysis': competitor_analysis_agent,
            'major_takeaways': major_takeaways_agent,
            'news_summary': news_summary_agent
        }
    
    def _prepare_financial_data_prompt(self, data: Dict, company_name: str, company_ticker: str, text_type: str = "") -> str:
        """Convert financial data to markdown format for agent consumption."""
        
        financial_metrics = data.get('financial_metrics')
        peer_ebitda = data.get('peer_ebitda')
        peer_ev_ebitda = data.get('peer_ev_ebitda')
        company_news = data.get('company_news')
        sector = data.get('sector') or data.get('company_sector') or data.get('business_sector') or 'Unknown Sector'
        industry = data.get('industry') or data.get('company_industry') or 'Unknown Industry'
        company_overview = data.get('company_overview') or data.get('overview') or ''
        investment_overview = data.get('investment_overview') or data.get('investment_update') or ''
        valuation_overview = data.get('valuation_overview') or data.get('valuation_analysis') or ''
        competitor_analysis = data.get('competitor_analysis') or data.get('competitive_analysis') or ''
        valuation_data = data.get('valuation_data') or data.get('valuation_summary') or {}
        
        prompt = f"Financial data for {company_name} ({company_ticker}):\n\n"
        prompt += "## Company Context\n"
        prompt += f"Company Name: {company_name}\n"
        prompt += f"Ticker: {company_ticker}\n"
        prompt += f"Sector: {sector}\n"
        prompt += f"Industry: {industry}\n\n"

        if company_overview:
            prompt += "## Company Overview Context\n"
            prompt += str(company_overview).strip() + "\n\n"

        if investment_overview and text_type in {"risks", "major_takeaways", "investment_overview"}:
            prompt += "## Investment Overview Context\n"
            prompt += str(investment_overview).strip() + "\n\n"

        if valuation_overview and text_type in {"risks", "major_takeaways", "valuation_overview"}:
            prompt += "## Valuation Context\n"
            prompt += str(valuation_overview).strip() + "\n\n"

        if competitor_analysis and text_type in {"risks", "major_takeaways", "competitor_analysis"}:
            prompt += "## Competitive Context\n"
            prompt += str(competitor_analysis).strip() + "\n\n"

        if valuation_data and isinstance(valuation_data, dict) and text_type in {"risks", "major_takeaways", "valuation_overview"}:
            prompt += "## Valuation Output Summary\n"
            for key, value in valuation_data.items():
                if key == "individual_results":
                    continue
                prompt += f"{key}: {value}\n"
            prompt += "\n"

        if text_type == "risks":
            prompt += "## Sector and Macro Risk Lens\n"
            prompt += self._get_sector_risk_context(str(sector), str(industry), str(company_name)) + "\n\n"
            prompt += "## Recommended Risk Candidate Set\n"
            prompt += self._get_sector_risk_candidates(str(sector), str(industry), str(company_name)) + "\n\n"
        
        if text_type == "risks":
            prompt += "## Risk-Relevant Financial Snapshot\n"
            prompt += self._prepare_risk_financial_snapshot(financial_metrics) + "\n\n"
            prompt += (
                "Risk writing instruction: Do not create risks directly from individual forecast-table movements such as SG&A margin changes, "
                "contribution margin changes, EBITDA margin changes, EPS gaps, PE ratio changes, or year-to-year revenue growth movements. "
                "The final risk titles must come primarily from the Recommended Risk Candidate Set and sector/business context. "
                "Use the financial snapshot only to support broader business, industry, macro, execution, balance-sheet, or valuation-expectation risks.\n\n"
            )
            prompt += (
                "Hard restriction: Do not use these as risk titles or main risk themes: Reliance on Revenue Growth, Volatile Revenue Growth, "
                "EBITDA Margin Improvement Dependency, SG&A Efficiency Concerns, Aggressive SG&A Reduction, PE Ratio Volatility, "
                "Stagnant EPS Growth, or Uncertainty of Future EPS.\n\n"
            )
        else:
            if financial_metrics is not None and not financial_metrics.empty:
                prompt += f"## {company_name} Financial Metrics and Forecasts\n"
                prompt += financial_metrics.to_markdown() + "\n\n"
            
            if peer_ebitda is not None and not peer_ebitda.empty:
                prompt += "## Peer EBITDA Comparison\n"
                prompt += peer_ebitda.to_markdown() + "\n\n"
                
            if peer_ev_ebitda is not None and not peer_ev_ebitda.empty:
                prompt += "## Peer EV/EBITDA Comparison\n" 
                prompt += peer_ev_ebitda.to_markdown() + "\n\n"

        # News section intentionally excluded from the risk/report prompt pipeline.
        
        return prompt

    def _prepare_risk_financial_snapshot(self, financial_metrics) -> str:
        """Prepare a concise financial snapshot for risk generation without overwhelming the agent with full forecast tables."""
        if financial_metrics is None or financial_metrics.empty or "metrics" not in financial_metrics.columns:
            return "No detailed financial snapshot available. Use sector, industry, and business-model context to identify risks."

        year_cols = [c for c in financial_metrics.columns if isinstance(c, str) and (c.endswith("A") or c.endswith("E"))]
        if not year_cols:
            return "No year-wise financial snapshot available. Use sector, industry, and business-model context to identify risks."

        try:
            year_cols = sorted(year_cols, key=lambda x: int(x.replace("A", "").replace("E", "")))
        except Exception:
            pass

        latest_col = year_cols[-1]
        prior_col = year_cols[-2] if len(year_cols) >= 2 else latest_col
        preferred_metrics = [
            "Revenue",
            "Net Margin",
            "Current Ratio",
            "Debt/Equity",
            "Debt/Assets",
            "EBITDA/Int Exp",
            "Cash Flow to Debt Ratio",
            "EV/EBITDA",
        ]

        lines = []
        for metric in preferred_metrics:
            row = financial_metrics[financial_metrics["metrics"] == metric]
            if row.empty:
                continue
            latest_val = row[latest_col].iloc[0] if latest_col in row.columns else "N/A"
            prior_val = row[prior_col].iloc[0] if prior_col in row.columns else "N/A"
            lines.append(f"{metric}: {prior_col}={prior_val}; {latest_col}={latest_val}")

        if not lines:
            return "Financial table exists, but no risk-relevant snapshot metrics were found. Use sector, industry, and business-model context to identify risks."

        return "\n".join(lines)
    
    def _get_sector_risk_context(self, sector: str, industry: str, company_name: str = "") -> str:
        """Return a dynamic sector/macro risk lens for the risk agent."""
        combined = f"{sector} {industry} {company_name}".lower()

        if any(term in combined for term in ["energy", "oil", "gas", "refining", "petrochemical", "chemical", "materials", "metals", "mining"]):
            return (
                "Relevant risk lens: commodity price volatility, refining or product spread cycles, crude oil and feedstock costs, "
                "USD/INR movement, global demand conditions, regulatory intervention, environmental compliance, geopolitics, "
                "capex intensity, and cash-flow volatility. For diversified companies, also consider execution risk in consumer, digital, or new-energy businesses when applicable."
            )

        if any(term in combined for term in ["technology", "information technology", "it services", "software", "digital", "consulting"]):
            return (
                "Relevant risk lens: global client technology spending, US/EU macro slowdown, discretionary project delays, pricing pressure, "
                "currency movement, talent costs, attrition, automation and AI disruption, and execution risk on large transformation deals."
            )

        if any(term in combined for term in ["bank", "nbfc", "financial", "insurance", "asset management", "capital markets"]):
            return (
                "Relevant risk lens: interest-rate cycle, credit costs, asset quality, deposit and funding costs, liquidity, capital adequacy, "
                "regulatory changes, market volatility, and borrower repayment capacity."
            )

        if any(term in combined for term in ["consumer", "retail", "fmcg", "auto", "automobile", "apparel", "food", "beverage"]):
            return (
                "Relevant risk lens: inflation, consumer demand, rural and urban consumption trends, raw material costs, distribution intensity, "
                "competitive pricing, brand relevance, inventory management, and working-capital requirements."
            )

        if any(term in combined for term in ["telecom", "communication", "infrastructure", "utilities", "power"]):
            return (
                "Relevant risk lens: regulation, tariff or pricing intervention, capex intensity, leverage, technology upgrade cycles, spectrum or asset costs, "
                "cash-flow execution, and demand sensitivity to macro conditions."
            )

        return (
            "Relevant risk lens: macroeconomic growth, inflation, interest rates, currency movement, competitive intensity, regulation, execution risk, "
            "capital allocation, margin pressure, cash-flow conversion, and valuation-expectation risk. Apply only the risks that fit the company's actual business model."
        )

    def _get_sector_risk_candidates(self, sector: str, industry: str, company_name: str = "") -> str:
        """Return recommended risk titles so the risk agent does not default to forecast-table risks."""
        combined = f"{sector} {industry} {company_name}".lower()

        if any(term in combined for term in ["reliance", "energy", "oil", "gas", "refining", "petrochemical", "chemical", "materials"]):
            return (
                "1. Commodity and refining-cycle risk: crude oil prices, feedstock costs, petrochemical spreads, and refining margins can affect profitability and cash flow.\n"
                "2. Currency and global-demand risk: USD/INR movement and global energy or chemicals demand can affect input costs, export economics, and earnings volatility.\n"
                "3. Regulatory and ESG risk: fuel pricing, environmental compliance, carbon transition, and policy intervention can affect operations and valuation.\n"
                "4. Execution and capex risk: large investments in retail, digital, telecom, or new-energy platforms may face timing, return, or cash-flow risks.\n"
                "5. Valuation and capital-allocation risk: a diversified business with large capex needs must convert investment into durable cash flows to support valuation."
            )

        if any(term in combined for term in ["technology", "information technology", "it services", "software", "consulting", "tcs", "infosys", "wipro", "hcl"]):
            return (
                "1. Global client spending risk: slowdown in US/EU discretionary technology budgets can affect revenue growth and deal conversion.\n"
                "2. Pricing and competitive intensity risk: vendor consolidation, pricing pressure, or weaker deal wins can pressure margins.\n"
                "3. Currency risk: rupee appreciation or cross-currency volatility can affect reported revenue and margins.\n"
                "4. Talent and delivery risk: wage inflation, attrition, or execution issues in large transformation projects can affect profitability.\n"
                "5. Technology disruption risk: automation and AI adoption can change client demand, pricing models, and required capabilities."
            )

        if any(term in combined for term in ["bank", "nbfc", "financial", "insurance", "asset management", "capital markets"]):
            return (
                "1. Credit-cycle risk: weaker borrower repayment capacity can increase credit costs and asset-quality stress.\n"
                "2. Interest-rate and funding-cost risk: changes in rates or deposit costs can pressure margins and profitability.\n"
                "3. Liquidity and capital risk: funding constraints or capital requirements can affect growth and return ratios.\n"
                "4. Regulatory risk: changes in lending, provisioning, capital, or liquidity rules can affect earnings and valuation.\n"
                "5. Market and customer concentration risk: exposure to specific borrower segments or market volatility can increase earnings variability."
            )

        if any(term in combined for term in ["consumer", "retail", "fmcg", "auto", "automobile", "apparel", "food", "beverage"]):
            return (
                "1. Demand slowdown risk: weaker rural or urban consumption can affect volume growth and operating leverage.\n"
                "2. Input-cost inflation risk: raw material, energy, or logistics inflation can pressure margins if price hikes lag cost increases.\n"
                "3. Competitive intensity risk: pricing, promotions, or new entrants can affect market share and profitability.\n"
                "4. Distribution and inventory risk: execution issues across channels can affect working capital and sales momentum.\n"
                "5. Valuation-expectation risk: premium valuations require sustained growth, margin resilience, and cash-flow delivery."
            )

        return (
            "1. Macro demand risk: weaker economic growth can affect revenue growth and operating leverage.\n"
            "2. Margin and cost risk: inflation, input costs, or pricing pressure can affect profitability.\n"
            "3. Competitive risk: market-share loss, pricing pressure, or business-model disruption can affect growth.\n"
            "4. Regulatory or execution risk: policy changes, compliance needs, or project delays can affect operations and cash flow.\n"
            "5. Financial and valuation risk: leverage, cash-flow conversion, or unmet expectations can affect investor sentiment."
        )

    async def generate_text_section(self, data: Dict, text_type: str, company_name: str, company_ticker: str) -> str:
        """Generate text section using appropriate agent."""
        
        if text_type not in self.agents:
            raise ValueError(f"Unknown text type: {text_type}")
        
        # Prepare the data prompt
        financial_prompt = self._prepare_financial_data_prompt(data, company_name, company_ticker, text_type=text_type)
        if text_type == "risks":
            print("\n========== RISKS PROMPT START ==========\n")
            print(financial_prompt)
            print("\n========== RISKS PROMPT END ==========\n")
        
        # Get the appropriate agent
        agent = self.agents[text_type]
        
        # Check if a custom model is specified via environment variable
        custom_model = os.getenv('OPENAI_MODEL_NAME')
        
        # Run the agent with optional custom model
        if custom_model:
            run_config = RunConfig(
                model_settings=ModelSettings(model=custom_model)
            )
            result = await Runner.run(agent, financial_prompt, run_config=run_config)
        else:
            result = await Runner.run(agent, financial_prompt)
        
        # Field mapping for each text type
        field_mapping = {
            'tagline': 'tagline',
            'company_overview': 'overview',
            'investment_overview': 'investment_update',
            'valuation_overview': 'valuation_analysis',
            'risks': 'risk_analysis',
            'competitor_analysis': 'competitive_analysis',
            'major_takeaways': 'takeaways',
            'news_summary': 'news_summary'
        }
        
        # Extract the text based on the response model with fallback
        try:
            field_name = field_mapping.get(text_type)
            if field_name and hasattr(result.final_output, field_name):
                return getattr(result.final_output, field_name)
            else:
                # Fallback: try to convert the output to string
                return str(result.final_output)
        except Exception as e:
            print(f"Warning: Error extracting field '{field_name}' from agent output: {e}")
            return str(result.final_output) if result.final_output else ""
